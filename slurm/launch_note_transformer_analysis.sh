#!/bin/bash
# Phase C of the note-transformer sweep: write the comparison and attention tables for Figure 5.
#
#   bash slurm/launch_note_transformer_analysis.sh                 # CPU job, both steps
#   GPU=1 bash slurm/launch_note_transformer_analysis.sh           # one L40S for the attention step
#   STEPS=compare bash slurm/launch_note_transformer_analysis.sh   # only the comparison tables
#
# Run after launch_note_transformer_array.sh has finished (endpoints without a tested checkpoint
# are reported and skipped). Then: python -m figures.prep.figure5 && R/render_all_figures.sh plot_figure_5.R
#
# Overrides (environment): ANCHOR, TAG, STEPS, N_BOOT, N_PATIENTS, ENDPOINTS, DEVICE, PARTITION, QOS,
# CPUS_PER_TASK, MEMORY, TIME_LIMIT, PROJECT_ROOT, CONDA_ENV_PREFIX, PYTHON_BIN.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}"
GPU="${GPU:-0}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
LOG_DIR="$PROJECT_ROOT/slurm/logs/note_transformer_analysis"
mkdir -p "$LOG_DIR"

SBATCH_ARGS=(--cpus-per-task="$CPUS_PER_TASK" --mem="$MEMORY" --time="$TIME_LIMIT"
             --output="$LOG_DIR/%j.out" --error="$LOG_DIR/%j.err")
if [[ "$GPU" == "1" ]]; then
    SBATCH_ARGS+=(--partition="${PARTITION:-gpu-l40s}" --qos="${QOS:-gpu_required}" --gres="${GPU_GRES:-gpu:1}")
    export DEVICE="${DEVICE:-cuda}"
else
    SBATCH_ARGS+=(--partition="${PARTITION:-normal}")
    [[ -n "${QOS:-}" ]] && SBATCH_ARGS+=(--qos="$QOS")
    export DEVICE="${DEVICE:-cpu}"
fi

echo "Analysis:  anchor=${ANCHOR:-treatment} tag=${TAG:-full_cohort} steps=${STEPS:-compare,attention} device=$DEVICE"
echo "Resources: $CPUS_PER_TASK CPUs, $MEMORY, $TIME_LIMIT"
sbatch "${SBATCH_ARGS[@]}" --export=ALL,PROJECT_ROOT="$PROJECT_ROOT" \
    "$PROJECT_ROOT/slurm/note_transformer_analysis_job.sh"
