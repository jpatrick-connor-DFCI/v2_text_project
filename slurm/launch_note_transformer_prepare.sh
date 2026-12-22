#!/bin/bash
# Phase A of the full-cohort note-transformer sweep: CPU preparation.
#
# Submits (1) one job that builds the shared note store for ANCHOR (the note vectors, written
# once, ~21 GB, instead of once per endpoint), then (2) an array that prepares a small
# store-backed bundle (outcomes/splits/patients + manifest) for every row of the endpoint
# manifest, starting after the store job succeeds. Both steps skip work that is already done.
#
# Endpoint manifest: slurm/slurm_manifests/note_transformer_tasks.tsv (scheme<TAB>event): death_met
# death + 7 mets and every ICD-3 event of full_cohort_endpoints.tsv. Regenerate with
#   python -m pipelines.note_transformer.full_cohort_plan manifest
#
# Usage:
#   bash slurm/launch_note_transformer_prepare.sh
#   SKIP_STORE=1 bash slurm/launch_note_transformer_prepare.sh          # store already built
#   MANIFEST=/path/smoke_tasks.tsv bash slurm/launch_note_transformer_prepare.sh
#   OVERWRITE=1 ...  rebuilds (store and bundles; a rebuilt store invalidates every bundle)
#
# Then run phase B: bash slurm/launch_note_transformer_array.sh
#
# The indexed store shares note counts across endpoints. At 50 rows per task,
# 484 endpoints need ten CPU array tasks in addition to the shared store job.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}"
ANCHOR="${ANCHOR:-treatment}"
PARTITION="${PARTITION:-normal}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_tasks.tsv}"
ROWS_PER_TASK="${ROWS_PER_TASK:-50}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
MEMORY="${MEMORY:-32G}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
STORE_CPUS="${STORE_CPUS:-8}"
STORE_MEMORY="${STORE_MEMORY:-96G}"
STORE_TIME="${STORE_TIME:-04:00:00}"
SKIP_STORE="${SKIP_STORE:-0}"
OVERWRITE="${OVERWRITE:-0}"

# *.tsv is gitignored, so the endpoint manifest is generated on the cluster from the Cox
# full_cohort_endpoints.tsv the first time this runs (only for the default manifest path).
DEFAULT_MANIFEST="$PROJECT_ROOT/slurm/slurm_manifests/note_transformer_tasks.tsv"
if [[ ! -f "$MANIFEST" && "$MANIFEST" == "$DEFAULT_MANIFEST" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_gpu}/bin/python}"
    echo "Generating $MANIFEST"
    (cd "$PROJECT_ROOT" && PYTHONPATH="$PROJECT_ROOT" \
        V2_DATA_PATH="${V2_DATA_PATH:-${DATA_PATH:-/data/gusev/USERS/jpconnor/data/v2_text_project}}" \
        "$PYTHON_BIN" -m pipelines.note_transformer.full_cohort_plan manifest --out "$MANIFEST")
fi
if [[ ! -f "$MANIFEST" ]]; then
    echo "Error: manifest not found: $MANIFEST"
    exit 1
fi
mkdir -p "$PROJECT_ROOT/slurm/slurm_manifests"
[[ "$ROWS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || { echo "ROWS_PER_TASK must be a positive integer" >&2; exit 1; }
snapshot=$(mktemp "$PROJECT_ROOT/slurm/slurm_manifests/tasks.XXXXXXXX")
# Count and slice the same nonempty rows, including a final line without a newline.
awk 'NF' "$MANIFEST" > "$snapshot"
MANIFEST=$snapshot
[[ -s "$MANIFEST" ]] || { echo "No pending tasks"; exit 0; }
N_ROWS=$(wc -l < "$MANIFEST")
N_TASKS=$(( (N_ROWS + ROWS_PER_TASK - 1) / ROWS_PER_TASK ))
MAX_TASK=$(( N_TASKS - 1 ))

LOG_DIR="$PROJECT_ROOT/slurm/array_note_transformer_prepare"
mkdir -p "$LOG_DIR/output" "$LOG_DIR/error"
JOB_SCRIPT="$PROJECT_ROOT/slurm/array_note_transformer_prepare.sh"
COMMON_EXPORT="ALL,PROJECT_ROOT=$PROJECT_ROOT,ANCHOR=$ANCHOR,MANIFEST=$MANIFEST,ROWS_PER_TASK=$ROWS_PER_TASK,OVERWRITE=$OVERWRITE"

echo "Manifest:      $MANIFEST ($N_ROWS endpoints)"
echo "Anchor:        $ANCHOR"
echo "Array:         $N_TASKS task(s) x $ROWS_PER_TASK rows, ${CPUS_PER_TASK} CPUs, ${MEMORY}, ${TIME_LIMIT}"

DEPENDENCY_ARGS=()
if [[ "$SKIP_STORE" != "1" ]]; then
    STORE_JOB=$(sbatch --parsable \
        --partition="$PARTITION" \
        --job-name=nt_store \
        --cpus-per-task="$STORE_CPUS" \
        --mem="$STORE_MEMORY" \
        --time="$STORE_TIME" \
        --output="$LOG_DIR/output/store_%j.out" \
        --error="$LOG_DIR/error/store_%j.err" \
        --export="$COMMON_EXPORT,MODE=store" \
        "$JOB_SCRIPT")
    echo "Store job:     $STORE_JOB (${STORE_CPUS} CPUs, ${STORE_MEMORY}, ${STORE_TIME})"
    DEPENDENCY_ARGS=(--dependency="afterok:${STORE_JOB}")
fi

ARRAY_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    ${DEPENDENCY_ARGS[@]+"${DEPENDENCY_ARGS[@]}"} \
    --array="0-${MAX_TASK}" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEMORY" \
    --time="$TIME_LIMIT" \
    --output="$LOG_DIR/output/%A_%a.out" \
    --error="$LOG_DIR/error/%A_%a.err" \
    --export="$COMMON_EXPORT,MODE=events" \
    "$JOB_SCRIPT")
echo "Prepare array: $ARRAY_JOB (--array=0-${MAX_TASK})"
echo "When it finishes: grep -h '\\[error\\]' $LOG_DIR/output/${ARRAY_JOB}_*.out; then bash slurm/launch_note_transformer_array.sh"
