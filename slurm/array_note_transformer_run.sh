#!/bin/bash

#SBATCH --job-name=nt_full_cohort
#SBATCH --partition=gpu-l40s
#SBATCH --qos=gpu_required
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/array_note_transformer_run/output/%A_%a.out
#SBATCH --error=slurm/array_note_transformer_run/error/%A_%a.err

# Phase B of the full-cohort note-transformer sweep (GPU). Each array task runs the endpoints the
# bins file assigns to it (task_id scheme event num_trials est_min inputs_dir transformer_root),
# one after another, each as search (PARALLEL_TRIALS trials at once on the one GPU) then test.
#
# Re-running is the recovery path, as for the Cox full-cohort array:
#   - completed endpoints are removed by the planner and rechecked by the runner;
#   - every run uses --resume, so a timed-out search continues from its last finished epoch;
#   - the deadline guard below stops starting endpoints that would not fit and lists them.
# Submitted by slurm/launch_note_transformer_array.sh; see that file for the environment variables.

ANCHOR=${ANCHOR:-treatment}
TAG=${TAG:-full_cohort}
PARALLEL_TRIALS=${PARALLEL_TRIALS:-4}
DEVICE=${DEVICE:-cuda}
PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}
BINS=${BINS:-$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_bins.tsv}

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "project root not found: $PROJECT_ROOT"
  exit 1
fi
cd "$PROJECT_ROOT" || { echo "Failed to cd into $PROJECT_ROOT"; exit 1; }
export PYTHONPATH="$PROJECT_ROOT"

CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_gpu}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN"
  exit 1
fi
"$PYTHON_BIN" -c "import config" 2>/dev/null || { echo "config not importable - check PYTHON_BIN / PYTHONPATH"; exit 1; }

# Deliberately enabled only after validating the environment and imports above.
set -euo pipefail

export V2_DATA_PATH=${V2_DATA_PATH:-${DATA_PATH:-/data/gusev/USERS/jpconnor/data/v2_text_project}}
export PYTHONUNBUFFERED=1
# Spawned search workers; the NVML check keeps the parent's torch.cuda.is_available() light.
export PYTORCH_NVML_BASED_CUDA_CHECK=1
THREADS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-$THREADS}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$THREADS}

if [[ ! -f "$BINS" ]]; then
  echo "Bins file not found: $BINS"
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi
if [[ "$DEVICE" == "cuda" ]]; then
  "$PYTHON_BIN" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "DEVICE=cuda but no CUDA device is visible (check --gres=gpu:1 / partition)."
    exit 1
  }
fi

ROWS=()
while IFS= read -r LINE; do
  ROWS+=("$LINE")
done < <(awk -F'\t' -v t="$SLURM_ARRAY_TASK_ID" '$1 == t' "$BINS")
if [[ -n "${MAX_ROWS:-}" && "${#ROWS[@]}" -gt "$MAX_ROWS" ]]; then
  ROWS=("${ROWS[@]:0:$MAX_ROWS}")
fi
if [[ "${#ROWS[@]}" -eq 0 ]]; then
  echo "No endpoints assigned to task ${SLURM_ARRAY_TASK_ID} in $BINS"
  exit 0
fi
echo "Task ${SLURM_ARRAY_TASK_ID}: ${#ROWS[@]} endpoint(s); tag=$TAG anchor=$ANCHOR parallel=$PARALLEL_TRIALS threads=$THREADS n_epochs=${N_EPOCHS:-config}"

# --- Deadline guard (as in array_cox.sh) ----------------------------------------
# Endpoints differ by up to ~100x in cost, so the guard budgets on each endpoint's own estimate
# from the bins file, scaled by the worst observed actual/estimate ratio once one has finished.
# The first pending endpoint always starts: a search that hits the wall resumes on the next run.
TIME_LIMIT_MIN="${TIME_LIMIT_MIN:-}"
if [[ -z "$TIME_LIMIT_MIN" ]] && command -v squeue >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
  _tl=$(squeue -h -j "$SLURM_JOB_ID" -O TimeLimit 2>/dev/null | tr -d ' ' || true)
  if [[ "$_tl" =~ ^[0-9]+-([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    _d=${_tl%%-*}; _rest=${_tl#*-}
    TIME_LIMIT_MIN=$(( _d * 1440 + 10#${_rest%%:*} * 60 + 10#$(echo "$_rest" | cut -d: -f2) ))
  elif [[ "$_tl" =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    TIME_LIMIT_MIN=$(( 10#${_tl%%:*} * 60 + 10#$(echo "$_tl" | cut -d: -f2) ))
  fi
fi
TIME_LIMIT_MIN="${TIME_LIMIT_MIN:-480}"
SAFETY_MIN="${SAFETY_MIN:-15}"
DEADLINE_MIN=$(( TIME_LIMIT_MIN - SAFETY_MIN ))
RATIO_PCT=100          # worst observed actual/estimate, in percent; never below 100
TASK_START=$SECONDS
STARTED=0
DONE_ROWS=0
SKIPPED_ROWS=0
FAILED_ROWS=()
DEFERRED_ROWS=()
echo "Deadline guard: limit=${TIME_LIMIT_MIN}m safety=${SAFETY_MIN}m usable=${DEADLINE_MIN}m"

for ROW in "${ROWS[@]}"; do
  IFS=$'\t' read -r _TID SCHEME EVENT NUM_TRIALS EST_MIN INPUTS_DIR ROOT <<< "$ROW"
  if [[ -z "${ROOT:-}" ]]; then
    echo "Malformed bins row: $ROW"
    exit 1
  fi
  if [[ -n "${NUM_TRIALS_OVERRIDE:-}" ]]; then NUM_TRIALS="$NUM_TRIALS_OVERRIDE"; fi
  # Ask for the endpoint's state first (no torch import, no note data): a finished endpoint is
  # counted as already done, and one that only lacks its comparison table costs seconds, so
  # neither is budgeted at its full training estimate or deferred by the deadline guard.
  STATE_FLAGS=()
  if [[ -n "${N_EPOCHS:-}" ]]; then STATE_FLAGS+=(--n-epochs "$N_EPOCHS"); fi
  STATE=$("$PYTHON_BIN" -m pipelines.note_transformer.completion --root "$ROOT/$TAG" \
      --inputs-dir "$INPUTS_DIR" --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" --tag "$TAG" \
      --num-trials "$NUM_TRIALS" --device "$DEVICE" --num-threads "$THREADS" \
      ${STATE_FLAGS[@]+"${STATE_FLAGS[@]}"} 2>/dev/null | tail -n 1) || STATE=pending
  if [[ "$STATE" == "complete" ]]; then
    SKIPPED_ROWS=$((SKIPPED_ROWS + 1))
    echo "[skip] $SCHEME:$EVENT already complete with matching settings"
    continue
  fi
  ELAPSED_MIN=$(( (SECONDS - TASK_START) / 60 ))
  NEED_MIN=$(( EST_MIN * RATIO_PCT / 100 ))
  if [[ "$STATE" == "compare" ]]; then NEED_MIN=0; fi   # comparison table only: no training
  # The Python runner verifies provenance and all outputs again before loading note data.
  if [[ "$STARTED" -gt 0 && $(( ELAPSED_MIN + NEED_MIN )) -gt "$DEADLINE_MIN" ]]; then
    DEFERRED_ROWS+=("$SCHEME:$EVENT")
    echo "[deadline] ${ELAPSED_MIN}m elapsed + ~${NEED_MIN}m for $SCHEME:$EVENT exceeds ${DEADLINE_MIN}m; deferred"
    continue  # a later, smaller endpoint in this bin may still fit
  fi

  echo "== $SCHEME:$EVENT  trials=$NUM_TRIALS est=${EST_MIN}m (budget ${NEED_MIN}m)  inputs=$INPUTS_DIR"
  STARTED=$((STARTED + 1))
  ROW_START=$SECONDS
  RUN_FLAGS=()
  if [[ -n "${N_EPOCHS:-}" ]]; then RUN_FLAGS+=(--n-epochs "$N_EPOCHS"); fi
  if "$PYTHON_BIN" -m pipelines.note_transformer.run_os_transformer \
      --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" --inputs-dir "$INPUTS_DIR" --tag "$TAG" \
      --stage all --resume --num-trials "$NUM_TRIALS" --parallel-trials "$PARALLEL_TRIALS" \
      --device "$DEVICE" --num-threads "$THREADS" ${RUN_FLAGS[@]+"${RUN_FLAGS[@]}"}; then
    DONE_ROWS=$((DONE_ROWS + 1))
    ROW_MIN=$(( (SECONDS - ROW_START) / 60 ))
    if [[ "$STATE" != "compare" && "$EST_MIN" -gt 0 && -z "${N_EPOCHS:-}" ]]; then
      _r=$(( ROW_MIN * 100 / EST_MIN ))
      [[ "$_r" -gt "$RATIO_PCT" ]] && RATIO_PCT="$_r"
    fi
    echo "[time] $SCHEME:$EVENT ${ROW_MIN}m (estimated ${EST_MIN}m; guard ratio now ${RATIO_PCT}%)"
  else
    echo "[error] $SCHEME:$EVENT failed"
    FAILED_ROWS+=("$SCHEME:$EVENT")
  fi
done

echo "Task ${SLURM_ARRAY_TASK_ID}: ${DONE_ROWS} finished, ${SKIPPED_ROWS} already done, ${#FAILED_ROWS[@]} failed, ${#DEFERRED_ROWS[@]} deferred in $(( (SECONDS - TASK_START) / 60 ))m"
if [[ "${#DEFERRED_ROWS[@]}" -gt 0 ]]; then
  echo "[deadline] deferred (re-run the launcher to pick them up): ${DEFERRED_ROWS[*]}"
fi
if [[ "${#FAILED_ROWS[@]}" -gt 0 ]]; then
  echo "[error] failed: ${FAILED_ROWS[*]}"
  exit 1
fi
