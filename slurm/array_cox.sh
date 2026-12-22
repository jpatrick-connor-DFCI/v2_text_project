#!/bin/bash
#SBATCH --job-name=v2_cox
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-0%1
#
# One array task fits ROWS_PER_TASK manifest rows (scheme<TAB>event). Submit it through
# launch_full_cohort.sh or launch_feature_comp.sh, which size the array and set MODE.
#
#   MODE=full_cohort   text + base models, treatment anchor   (run_full_cohort_event)
#   MODE=feature_comp  six modality models, sequencing anchor (run_feature_comp_task --modality all)
#
# All of a task's rows that share a scheme run in ONE Python process, so the feature frame is
# loaded once. Every endpoint is isolated inside that process, and finished endpoints are
# skipped, so a task that fails or times out is resumed by simply submitting the array again.
#
# The Cox engine starts one worker process per CPU (bounded by the job's memory), each
# single-threaded: do not raise the BLAS thread counts below.
set -uo pipefail

MODE=${MODE:?set MODE=full_cohort or MODE=feature_comp}
PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}
MANIFEST=${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/${MODE}_tasks.tsv}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_project}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}
COXNET_MAX_ITER=${COXNET_MAX_ITER:-1000}
SELECTION_METRIC=${SELECTION_METRIC:-mean_auc(t)}

case "$MODE" in
  full_cohort)
    ROWS_PER_TASK=${ROWS_PER_TASK:-20}
    MODULE=pipelines.training.run_full_cohort_event;  EXTRA=(--anchor "${ANCHOR:-treatment}") ;;
  feature_comp)
    ROWS_PER_TASK=${ROWS_PER_TASK:-10}
    MODULE=pipelines.training.run_feature_comp_task;  EXTRA=(--anchor "${ANCHOR:-sequencing}" --modality "${MODALITY:-all}") ;;
  *) echo "Unsupported MODE: $MODE"; exit 1 ;;
esac
[[ -f "$MANIFEST" ]] || { echo "Manifest not found: $MANIFEST"; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { echo "Python executable not found: $PYTHON_BIN"; exit 1; }
cd "$PROJECT_ROOT" || { echo "Failed to cd into $PROJECT_ROOT"; exit 1; }
export PYTHONPATH="$PROJECT_ROOT"
export V2_DATA_PATH=${V2_DATA_PATH:-/data/gusev/USERS/jpconnor/data/v2_text_project/}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PYTHON_BIN" -c "import config" || { echo "config not importable - check PYTHON_BIN / PYTHONPATH"; exit 1; }

OVERWRITE_FLAG=()
[[ "${OVERWRITE:-0}" == "1" ]] && OVERWRITE_FLAG=(--overwrite)

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
START_LINE=$((TASK_ID * ROWS_PER_TASK + 1))
END_LINE=$((START_LINE + ROWS_PER_TASK - 1))
ROWS=$(sed -n "${START_LINE},${END_LINE}p" "$MANIFEST" | awk 'NF')
if [[ -z "$ROWS" ]]; then
  echo "No rows assigned to task ${TASK_ID} (rows ${START_LINE}-${END_LINE})"
  exit 0
fi
echo "Task ${TASK_ID}: mode=${MODE}, manifest rows ${START_LINE}-${END_LINE}, ${SLURM_CPUS_PER_TASK:-all} CPUs"

FAILED=0
for SCHEME in $(echo "$ROWS" | cut -f1 | awk '!seen[$0]++'); do
  EVENTS=()
  while IFS= read -r event; do
    EVENTS+=("$event")
  done < <(echo "$ROWS" | awk -F'\t' -v s="$SCHEME" '$1 == s {print $2}')
  echo "=== ${SCHEME}: ${#EVENTS[@]} endpoint(s) ==="
  SECONDS=0
  if ! "$PYTHON_BIN" -m "$MODULE" --scheme "$SCHEME" --events "${EVENTS[@]}" "${EXTRA[@]}" \
      --max-iter "$COXNET_MAX_ITER" --selection-metric "$SELECTION_METRIC" \
      ${OVERWRITE_FLAG[@]+"${OVERWRITE_FLAG[@]}"}; then
    echo "[error] ${SCHEME}: at least one endpoint failed (see above)"
    FAILED=1
  fi
  echo "=== ${SCHEME}: $((SECONDS / 60))m ==="
done
exit "$FAILED"
