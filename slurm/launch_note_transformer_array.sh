#!/bin/bash
# Phase B of the full-cohort note-transformer sweep: GPU training + held-out test.
#
# Run after the inputs are prepared (the transformer_prepare stage, run("transformer_prepare") in
# run_pipeline.ipynb). This launcher:
#   1. rebuilds the bins file from the prepared bundles (cost-balanced array tasks, each sized to
#      fit the 8 h GPU wall; see pipelines/note_transformer/full_cohort_plan.py), and
#   2. submits one GPU array, at most MAX_CONCURRENT tasks running at once.
# Each task runs its endpoints one after another; each endpoint searches PARALLEL_TRIALS trials at
# once on its GPU (default 4, ~3x faster than one at a time), then tests the selected checkpoint.
#
# Re-run the same command to finish the sweep: finished endpoints (test/complete.json) are
# skipped, timed-out searches resume at their last epoch, deferred endpoints are picked up.
# Outputs: <scheme results>/note_transformer[_<event>]/<TAG>/{search,test}/ (TAG default full_cohort).
#
# Usage:
#   bash slurm/launch_note_transformer_array.sh
#   DRY_RUN=1 bash slurm/launch_note_transformer_array.sh             # print the plan, submit nothing
#   ARRAY=0-1 MAX_ROWS=1 N_EPOCHS=2 NUM_TRIALS_OVERRIDE=4 TAG=array_smoke TIME_LIMIT=01:00:00 \
#     bash slurm/launch_note_transformer_array.sh                     # GPU smoke on 2 tasks
#   MAX_CONCURRENT=16 bash slurm/launch_note_transformer_array.sh
#
# Trials: DEATH_MET_TRIALS (default 20) for death/mets, ICD3_TRIALS (default 10) for ICD-3.
# Cost-model overrides go to the planner through PLAN_ARGS, e.g. after the first array:
#   PLAN_ARGS="--sec-per-train-event 0.0015 --startup-min 5" bash slurm/launch_note_transformer_array.sh
# A fixed bins file can be reused with BINS=/path REUSE_BINS=1.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}"
ANCHOR="${ANCHOR:-treatment}"
TAG="${TAG:-full_cohort}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_tasks.tsv}"
BINS="${BINS:-$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_bins.tsv}"
REUSE_BINS="${REUSE_BINS:-0}"
DEATH_MET_TRIALS="${DEATH_MET_TRIALS:-20}"
ICD3_TRIALS="${ICD3_TRIALS:-10}"
PARALLEL_TRIALS="${PARALLEL_TRIALS:-4}"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"
PLAN_ARGS="${PLAN_ARGS:-}"
DRY_RUN="${DRY_RUN:-0}"
DEVICE="${DEVICE:-cuda}"
PARTITION="${PARTITION:-gpu-l40s}"
QOS="${QOS:-gpu_required}"
GPU_GRES="${GPU_GRES:-gpu:1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"  # gpu-l40s / gpu_required max walltime is 8h

CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_gpu}"
PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
export V2_DATA_PATH="${V2_DATA_PATH:-${DATA_PATH:-/data/gusev/USERS/jpconnor/data/v2_text_project}}"

if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$PROJECT_ROOT/slurm/slurm_manifests"
    snapshot=$(mktemp "$PROJECT_ROOT/slurm/slurm_manifests/bins.XXXXXXXX")
    if [[ "$REUSE_BINS" == "1" ]]; then cp "$BINS" "$snapshot"; fi
    ORIGINAL_BINS=$BINS
    BINS=$snapshot
fi
if [[ "$REUSE_BINS" != "1" ]]; then
    PLAN_FLAGS=(bins --manifest "$MANIFEST" --out "$BINS" --anchor "$ANCHOR"
                --death-met-trials "$DEATH_MET_TRIALS" --other-trials "$ICD3_TRIALS"
                --parallel-trials "$PARALLEL_TRIALS" --max-concurrent "$MAX_CONCURRENT")
    PLAN_FLAGS+=(--tag "$TAG" --device "$DEVICE" --num-threads "$CPUS_PER_TASK")
    [[ -n "${N_EPOCHS:-}" ]] && PLAN_FLAGS+=(--n-epochs "$N_EPOCHS")
    [[ -n "${NUM_TRIALS_OVERRIDE:-}" ]] && PLAN_FLAGS+=(--trials-override "$NUM_TRIALS_OVERRIDE")
    [[ "$DRY_RUN" == "1" ]] && PLAN_FLAGS+=(--dry-run)
    # shellcheck disable=SC2086  # PLAN_ARGS is a deliberately word-split flag string
    (cd "$PROJECT_ROOT" && PYTHONPATH="$PROJECT_ROOT" "$PYTHON_BIN" -m pipelines.note_transformer.full_cohort_plan \
        "${PLAN_FLAGS[@]}" $PLAN_ARGS)
fi
if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1: nothing submitted"
    exit 0
fi
if [[ "$REUSE_BINS" != "1" ]]; then cp "$BINS" "$ORIGINAL_BINS"; fi
if [[ ! -s "$BINS" ]]; then
    echo "No pending GPU work"
    exit 0
fi

MAX_TASK=$(cut -f1 "$BINS" | sort -n | tail -1)
ARRAY="${ARRAY:-0-${MAX_TASK}}"

echo "Bins:          $BINS ($(wc -l < "$BINS") endpoints, tasks 0-${MAX_TASK})"
echo "Array:         --array=${ARRAY}%${MAX_CONCURRENT}   tag=$TAG anchor=$ANCHOR"
echo "Per task:      ${PARALLEL_TRIALS} trials at once, device=$DEVICE, ${CPUS_PER_TASK} CPUs, ${MEMORY}, ${TIME_LIMIT}, gres=$GPU_GRES, partition=$PARTITION, qos=$QOS"
[[ -n "${N_EPOCHS:-}${MAX_ROWS:-}${NUM_TRIALS_OVERRIDE:-}" ]] && \
    echo "Smoke:         n_epochs=${N_EPOCHS:-config} max_rows=${MAX_ROWS:-all} trials_override=${NUM_TRIALS_OVERRIDE:-none}"

LOG_DIR="$PROJECT_ROOT/slurm/array_note_transformer_run"
mkdir -p "$LOG_DIR/output" "$LOG_DIR/error"
sbatch \
    --partition="$PARTITION" \
    --qos="$QOS" \
    --gres="$GPU_GRES" \
    --array="${ARRAY}%${MAX_CONCURRENT}" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEMORY" \
    --time="$TIME_LIMIT" \
    --output="$LOG_DIR/output/%A_%a.out" \
    --error="$LOG_DIR/error/%A_%a.err" \
    --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",ANCHOR="$ANCHOR",TAG="$TAG",BINS="$BINS",PARALLEL_TRIALS="$PARALLEL_TRIALS",DEVICE="$DEVICE",CONDA_ENV_PREFIX="$CONDA_ENV_PREFIX",N_EPOCHS="${N_EPOCHS:-}",MAX_ROWS="${MAX_ROWS:-}",NUM_TRIALS_OVERRIDE="${NUM_TRIALS_OVERRIDE:-}" \
    "$PROJECT_ROOT/slurm/array_note_transformer_run.sh"
