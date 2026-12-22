#!/bin/bash

#SBATCH --job-name=nt_prepare
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/array_note_transformer_prepare/output/%A_%a.out
#SBATCH --error=slurm/array_note_transformer_prepare/error/%A_%a.err

# Phase A of the full-cohort note-transformer sweep (CPU). Two modes:
#   MODE=store  build the shared note store for ANCHOR once (one job, not an array)
#   MODE=events prepare store-backed input bundles for ROWS_PER_TASK manifest rows per array task
# Rows of one scheme in a task are prepared in one process, so the scheme's prediction df is loaded
# once per task. Already-prepared, up-to-date bundles are skipped, so re-running is safe.
# Submitted by slurm/launch_note_transformer_prepare.sh; see that file for the environment variables.

MODE=${MODE:-events}
ANCHOR=${ANCHOR:-treatment}
PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}
MANIFEST=${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_tasks.tsv}
ROWS_PER_TASK=${ROWS_PER_TASK:-50}

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "project root not found: $PROJECT_ROOT"
  exit 1
fi
cd "$PROJECT_ROOT" || { echo "Failed to cd into $PROJECT_ROOT"; exit 1; }
export PYTHONPATH="$PROJECT_ROOT"

# The GPU env also runs on CPU nodes; it has torch, which bundle validation (load_data) imports.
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
THREADS=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-$THREADS}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$THREADS}

OVERWRITE_FLAG=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_FLAG=(--overwrite)
fi

if [[ "$MODE" == "store" ]]; then
  echo "Building the shared note store: anchor=$ANCHOR"
  "$PYTHON_BIN" -m pipelines.note_transformer.prepare_os_inputs \
    --build-notes-store --anchor "$ANCHOR" ${OVERWRITE_FLAG[@]+"${OVERWRITE_FLAG[@]}"}
  exit 0
fi
if [[ "$MODE" != "events" ]]; then
  echo "MODE must be store or events, got: $MODE"
  exit 1
fi

if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest not found: $MANIFEST"
  exit 1
fi
TOTAL_ROWS=$(wc -l < "$MANIFEST")
START_LINE=$((SLURM_ARRAY_TASK_ID * ROWS_PER_TASK + 1))
END_LINE=$((START_LINE + ROWS_PER_TASK - 1))
if [[ "$START_LINE" -gt "$TOTAL_ROWS" ]]; then
  echo "No rows assigned to task ${SLURM_ARRAY_TASK_ID} (start=${START_LINE}, total=${TOTAL_ROWS})"
  exit 0
fi
[[ "$END_LINE" -gt "$TOTAL_ROWS" ]] && END_LINE="$TOTAL_ROWS"
echo "Task ${SLURM_ARRAY_TASK_ID}: preparing manifest rows ${START_LINE}-${END_LINE} (anchor=$ANCHOR)"

# Manifest rows are scheme-contiguous: each run of same-scheme rows is prepared in one process.
FAILED=0
prepare_group() {
  local scheme="$1" events="$2"
  [[ -z "$scheme" ]] && return 0
  echo "== $scheme: $events"
  if ! "$PYTHON_BIN" -m pipelines.note_transformer.prepare_os_inputs \
      --scheme "$scheme" --events "$events" --anchor "$ANCHOR" --cohort text \
      --notes-store auto ${OVERWRITE_FLAG[@]+"${OVERWRITE_FLAG[@]}"}; then
    echo "[error] one or more $scheme events failed (see [error] lines above)"
    FAILED=1
  fi
}
GROUP_SCHEME=""
GROUP_EVENTS=""
while IFS=$'\t' read -r SCHEME EVENT EXTRA; do
  [[ -z "${SCHEME:-}" ]] && continue
  if [[ -n "${EXTRA:-}" || -z "${EVENT:-}" ]]; then
    echo "Unsupported manifest row: expected 'scheme<TAB>event'"
    exit 1
  fi
  if [[ "$SCHEME" != "$GROUP_SCHEME" ]]; then
    prepare_group "$GROUP_SCHEME" "$GROUP_EVENTS"
    GROUP_SCHEME="$SCHEME"
    GROUP_EVENTS="$EVENT"
  else
    GROUP_EVENTS="$GROUP_EVENTS,$EVENT"
  fi
done < <(sed -n "${START_LINE},${END_LINE}p" "$MANIFEST")
prepare_group "$GROUP_SCHEME" "$GROUP_EVENTS"
exit "$FAILED"
