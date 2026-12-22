#!/bin/bash
#SBATCH --job-name=v2_nt_analysis
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#
# After the note-transformer sweep: the tables behind Figure 5.
#   1. compare_pooled      transformer vs mean-pooled Cox text model on the Cox hold-out (panel a)
#   2. analyze_attention   attention / occlusion note tables for death + 7 metastasis endpoints (b-d)
# Submit through launch_note_transformer_analysis.sh. Both steps only read the sweep's outputs;
# cached note tables newer than their checkpoint are reused.
#
# Environment: ANCHOR (treatment), TAG (full_cohort), DEVICE (auto), N_BOOT (500), N_PATIENTS (300),
# ENDPOINTS (optional <scheme>:<event>,...), STEPS (compare,attention), PROJECT_ROOT, PYTHON_BIN,
# CONDA_ENV_PREFIX, V2_DATA_PATH.
set -uo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}
ANCHOR=${ANCHOR:-treatment}
TAG=${TAG:-full_cohort}
DEVICE=${DEVICE:-auto}
N_BOOT=${N_BOOT:-500}
N_PATIENTS=${N_PATIENTS:-300}
STEPS=${STEPS:-compare,attention}
CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_gpu}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}

[[ -x "$PYTHON_BIN" ]] || { echo "Python executable not found: $PYTHON_BIN"; exit 1; }
cd "$PROJECT_ROOT" || { echo "Failed to cd into $PROJECT_ROOT"; exit 1; }
export PYTHONPATH="$PROJECT_ROOT"
export V2_DATA_PATH=${V2_DATA_PATH:-${DATA_PATH:-/data/gusev/USERS/jpconnor/data/v2_text_project}}
export PYTHONUNBUFFERED=1
THREADS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-$THREADS}

status=0
if [[ ",$STEPS," == *",compare,"* ]]; then
  echo "=== compare_pooled (anchor=$ANCHOR tag=$TAG n_boot=$N_BOOT) ==="
  "$PYTHON_BIN" -m pipelines.note_transformer.compare_pooled \
    --anchor "$ANCHOR" --tag "$TAG" --n-boot "$N_BOOT" || status=1
fi
if [[ ",$STEPS," == *",attention,"* ]]; then
  echo "=== analyze_attention (anchor=$ANCHOR tag=$TAG device=$DEVICE n_patients=$N_PATIENTS) ==="
  ATTENTION_FLAGS=(--anchor "$ANCHOR" --tag "$TAG" --device "$DEVICE" --n-patients "$N_PATIENTS")
  [[ -n "${ENDPOINTS:-}" ]] && ATTENTION_FLAGS+=(--endpoints "$ENDPOINTS")
  "$PYTHON_BIN" -m pipelines.note_transformer.analyze_attention "${ATTENTION_FLAGS[@]}" || status=1
fi
exit "$status"
