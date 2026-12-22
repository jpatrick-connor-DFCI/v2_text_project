#!/bin/bash

#SBATCH --job-name=note_transformer_os
#SBATCH --partition=gpu-l40s
#SBATCH --qos=gpu_required
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/note_transformer/%j.out
#SBATCH --error=slurm/note_transformer/%j.err

# Note-level survival transformer: prepare the per-note inputs, then run search / train /
# held-out test. Single job, not an array. Endpoint defaults to overall survival
# (death_met:death); set SCHEME and EVENT for other endpoints.
#
# Environment variables:
#   SCHEME       endpoint scheme (default death_met; e.g. vte)
#   EVENT        endpoint event column, time is tt_<EVENT> (default death; e.g. brainM, vte)
#   ANCHOR       treatment (default) or sequencing
#   COHORT       text (default; the Cox text cohort and its exact 20% test split) or all
#   TAG          run label under <scheme_results_dir>/note_transformer/<TAG>/ (default: default)
#   NUM_TRIALS   random-search trials (default 20 on GPU; use 5 on CPU)
#   PARALLEL_TRIALS  search trials trained at once on the one GPU (default 4; 1 = sequential).
#                One trial uses ~0.7 GB GPU memory and keeps one CPU core busy, so 4 fills
#                the GPU far better than 1. CPU threads are split across the workers.
#   STAGE        search | train | test | all (default all = search then test)
#   DEVICE       cuda (default; fails if no GPU is visible) | auto | cpu
#   CHECKPOINT   optional explicit checkpoint; only valid with STAGE=test
#   OVERWRITE    1 to replace existing inputs and stage outputs
#   RESUME       1 to resume a partly finished search or fit
#   MAX_PATIENTS optional patient subset for smoke runs (>=20; own inputs_smoke<N>/ dir, skips Cox split check)
#   N_EPOCHS     optional num_epochs override (smoke runs)
#   CONDA_ENV_PREFIX defaults to the GPU env clinical_notes_gpu (built from environment.yml)
#   PROJECT_ROOT, PYTHON_BIN, V2_DATA_PATH as in array_cox.sh
SCHEME=${SCHEME:-death_met}
EVENT=${EVENT:-death}
ANCHOR=${ANCHOR:-treatment}
COHORT=${COHORT:-text}
TAG=${TAG:-default}
NUM_TRIALS=${NUM_TRIALS:-20}
PARALLEL_TRIALS=${PARALLEL_TRIALS:-4}
STAGE=${STAGE:-all}
DEVICE=${DEVICE:-cuda}

PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}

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
# Parallel search uses spawned worker processes (each reloads the memory-mapped inputs, ~1 min
# at startup). The NVML-based check keeps the parent's torch.cuda.is_available() lightweight.
export PYTORCH_NVML_BASED_CUDA_CHECK=1

# Torch gets its thread count from --num-threads below; keep BLAS libraries from oversubscribing.
THREADS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
# Polars/Rayon otherwise size their pool to every core on the node, not the SLURM allocation.
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-$THREADS}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$THREADS}

mkdir -p slurm/note_transformer

# GPU check: log what the job sees, and fail fast if CUDA was requested but is not visible.
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi
"$PYTHON_BIN" -c "
import torch
ok = torch.cuda.is_available()
print(f'torch {torch.__version__}  cuda_available={ok}  device={torch.cuda.get_device_name(0) if ok else None}')
"
if [[ "$DEVICE" == "cuda" ]]; then
  "$PYTHON_BIN" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "DEVICE=cuda but no CUDA device is visible (check --gres=gpu:1 / partition). Use DEVICE=cpu for a CPU run."
    exit 1
  }
fi

if [[ "$COHORT" != "text" && "$COHORT" != "all" ]]; then
  echo "COHORT must be text or all, got: $COHORT"
  exit 1
fi
if [[ -n "${CHECKPOINT:-}" && "$STAGE" != "test" ]]; then
  echo "CHECKPOINT is only valid with STAGE=test"
  exit 1
fi

# One inputs directory, resolved once, passed to both commands. The cohort=all bundle lives
# in inputs_all/ and is never picked up by the runner's default lookup.
INPUTS_DIR=$("$PYTHON_BIN" -c "
from pipelines.note_transformer.prepare_os_inputs import default_inputs_dir
print(default_inputs_dir('$ANCHOR', '$COHORT', ${MAX_PATIENTS:-None}, '$SCHEME', '$EVENT'))
")
echo "Endpoint=$SCHEME:$EVENT anchor=$ANCHOR cohort=$COHORT tag=$TAG stage=$STAGE device=$DEVICE trials=$NUM_TRIALS parallel=$PARALLEL_TRIALS threads=$THREADS"
echo "Inputs: $INPUTS_DIR  max_patients=${MAX_PATIENTS:-all}  n_epochs=${N_EPOCHS:-config}"

PREPARE_FLAGS=()
RUN_FLAGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  PREPARE_FLAGS+=(--overwrite)
  RUN_FLAGS+=(--overwrite)
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  RUN_FLAGS+=(--resume)
fi
if [[ -n "${MAX_PATIENTS:-}" ]]; then
  PREPARE_FLAGS+=(--max-patients "$MAX_PATIENTS")
fi
if [[ -n "${N_EPOCHS:-}" ]]; then
  RUN_FLAGS+=(--n-epochs "$N_EPOCHS")
fi
if [[ -n "${CHECKPOINT:-}" ]]; then
  RUN_FLAGS+=(--checkpoint "$CHECKPOINT")
fi

"$PYTHON_BIN" -m pipelines.note_transformer.prepare_os_inputs \
  --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" --cohort "$COHORT" --inputs-dir "$INPUTS_DIR" \
  ${PREPARE_FLAGS[@]+"${PREPARE_FLAGS[@]}"}

"$PYTHON_BIN" -m pipelines.note_transformer.run_os_transformer \
  --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" --inputs-dir "$INPUTS_DIR" --tag "$TAG" \
  --stage "$STAGE" --num-trials "$NUM_TRIALS" --parallel-trials "$PARALLEL_TRIALS" \
  --device "$DEVICE" --num-threads "$THREADS" \
  ${RUN_FLAGS[@]+"${RUN_FLAGS[@]}"}
