#!/bin/bash
# Submit the multimodal comparison models (sequencing anchor, all six modalities per endpoint) as a Slurm array.
#
#   python -m pipelines.training.build_slurm_manifests --skip-completed   # write the manifest first
#   bash slurm/launch_feature_comp.sh
#
# Overrides (environment): MANIFEST, ROWS_PER_TASK, CPUS_PER_TASK, MEMORY, TIME_LIMIT, PARTITION,
# MAX_CONCURRENT, OVERWRITE=1, COXNET_MAX_ITER, SELECTION_METRIC, PROJECT_ROOT.
# The batch size is sized for the 12 h limit and has not been timed on the cluster with the
# faster engine: time one real batch before raising ROWS_PER_TASK. A task that times out
# resumes on relaunch, since finished endpoints are skipped.
set -euo pipefail

MODE=feature_comp
PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/${MODE}_tasks.tsv}"
ROWS_PER_TASK="${ROWS_PER_TASK:-10}"
CPUS_PER_TASK="${CPUS_PER_TASK:-16}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
PARTITION="${PARTITION:-normal}"
MAX_CONCURRENT="${MAX_CONCURRENT:-}"

[[ -f "$MANIFEST" ]] || { echo "Manifest missing: $MANIFEST"; exit 1; }
mkdir -p "$PROJECT_ROOT/slurm/slurm_manifests"
[[ "$ROWS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || { echo "ROWS_PER_TASK must be a positive integer" >&2; exit 1; }
snapshot=$(mktemp "$PROJECT_ROOT/slurm/slurm_manifests/tasks.XXXXXXXX")
# Count and slice the same nonempty rows, including a final line without a newline.
awk 'NF' "$MANIFEST" > "$snapshot"
MANIFEST=$snapshot
[[ -s "$MANIFEST" ]] || { echo "No pending tasks"; exit 0; }
N_ROWS=$(wc -l < "$MANIFEST")
N_TASKS=$(( (N_ROWS + ROWS_PER_TASK - 1) / ROWS_PER_TASK ))
ARRAY="0-$(( N_TASKS - 1 ))${MAX_CONCURRENT:+%$MAX_CONCURRENT}"
LOG_DIR="$PROJECT_ROOT/slurm/logs/$MODE"
mkdir -p "$LOG_DIR"

echo "Mode:      $MODE"
echo "Manifest:  $MANIFEST ($N_ROWS endpoints)"
echo "Array:     $ARRAY, $ROWS_PER_TASK endpoints per task"
echo "Resources: $CPUS_PER_TASK CPUs, $MEMORY, $TIME_LIMIT per task"

sbatch \
    ${PARTITION:+--partition="$PARTITION"} \
    --job-name="v2_$MODE" \
    --array="$ARRAY" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEMORY" \
    --time="$TIME_LIMIT" \
    --output="$LOG_DIR/%A_%a.out" \
    --error="$LOG_DIR/%A_%a.err" \
    --export=ALL,MODE="$MODE",PROJECT_ROOT="$PROJECT_ROOT",MANIFEST="$MANIFEST",ROWS_PER_TASK="$ROWS_PER_TASK" \
    "$PROJECT_ROOT/slurm/array_cox.sh"
