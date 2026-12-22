#!/bin/bash
# Launch wrapper for note_transformer_job.sh.
#
# Submits one job that prepares the note-level inputs and runs the note-survival
# transformer (default endpoint: overall survival, death_met:death). Environment variables
# accepted by the job script (SCHEME, EVENT, ANCHOR, COHORT, TAG, NUM_TRIALS, STAGE, DEVICE, CHECKPOINT, OVERWRITE, RESUME,
# PROJECT_ROOT, CONDA_ENV_PREFIX, PYTHON_BIN) are forwarded.
#
# Usage:
#   bash slurm/launch_note_transformer.sh
#   NUM_TRIALS=5 TAG=cpu_trial bash slurm/launch_note_transformer.sh
#   ANCHOR=sequencing bash slurm/launch_note_transformer.sh
#   MAX_PATIENTS=200 N_EPOCHS=2 NUM_TRIALS=1 TAG=gpu_smoke TIME_LIMIT=01:00:00 bash slurm/launch_note_transformer.sh
#   STAGE=test CHECKPOINT=/path/to/best_model.pt bash slurm/launch_note_transformer.sh
#
# Defaults target the GPU partition: --partition=gpu-l40s --qos=gpu_required --gres=gpu:1,
# DEVICE=cuda (the job exits if no GPU is visible). MEMORY is CPU RAM, not GPU memory.
# CPU fallback (empty QOS / GPU_GRES clear the job script's GPU #SBATCH lines):
#   PARTITION=normal QOS= GPU_GRES= DEVICE=cpu NUM_TRIALS=5 bash slurm/launch_note_transformer.sh
# CPU_QOS (default: normal) is the QOS passed when QOS is empty.
# GPU jobs are capped at 8h walltime. If a run hits the limit, relaunch with the same TAG
# and RESUME=1 to continue the search/fit. If a CUDA
# kernel rejects deterministic mode, add --allow-nondeterministic by running the runner
# directly; the launcher does not expose it on purpose.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/v2_text_project}"
SCHEME="${SCHEME:-death_met}"
EVENT="${EVENT:-death}"
JOB_NAME="${JOB_NAME:-note_transformer_${EVENT}}"
ANCHOR="${ANCHOR:-treatment}"
COHORT="${COHORT:-text}"
TAG="${TAG:-default}"
NUM_TRIALS="${NUM_TRIALS:-20}"
PARALLEL_TRIALS="${PARALLEL_TRIALS:-4}"
STAGE="${STAGE:-all}"
DEVICE="${DEVICE:-cuda}"
PARTITION="${PARTITION-gpu-l40s}"
QOS="${QOS-gpu_required}"
CPU_QOS="${CPU_QOS:-normal}"
GPU_GRES="${GPU_GRES-gpu:1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"  # gpu-l40s / gpu_required max walltime is 8h

SBATCH_ARGS=()
if [[ -n "$PARTITION" ]]; then
    SBATCH_ARGS+=(--partition="$PARTITION")
fi
# Command-line flags override the job script's #SBATCH lines; empty values must be
# overridden explicitly, or the script's --qos=gpu_required / --gres=gpu:1 stay in force.
if [[ -n "$QOS" ]]; then
    SBATCH_ARGS+=(--qos="$QOS")
else
    SBATCH_ARGS+=(--qos="$CPU_QOS")
fi
if [[ -n "$GPU_GRES" ]]; then
    SBATCH_ARGS+=(--gres="$GPU_GRES")
else
    SBATCH_ARGS+=(--gres=none)
fi

echo "Endpoint:        $SCHEME:$EVENT   job: $JOB_NAME"
echo "Anchor / cohort: $ANCHOR / $COHORT   tag: $TAG   stage: $STAGE"
echo "Trials:          $NUM_TRIALS ($PARALLEL_TRIALS at a time)   device: $DEVICE   max_patients: ${MAX_PATIENTS:-all}   n_epochs: ${N_EPOCHS:-config}"
echo "Resources:       ${CPUS_PER_TASK} CPUs, ${MEMORY}, ${TIME_LIMIT}${GPU_GRES:+, gres=$GPU_GRES}, partition=${PARTITION:-default}, qos=${QOS:-$CPU_QOS}"

# #SBATCH --output/--error in the job script are relative to the submission directory;
# absolute paths here make the log location independent of where this launcher is run.
mkdir -p "$PROJECT_ROOT/slurm/note_transformer"
sbatch \
    ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"} \
    --job-name="$JOB_NAME" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEMORY" \
    --time="$TIME_LIMIT" \
    --output="$PROJECT_ROOT/slurm/note_transformer/%j.out" \
    --error="$PROJECT_ROOT/slurm/note_transformer/%j.err" \
    --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",SCHEME="$SCHEME",EVENT="$EVENT",ANCHOR="$ANCHOR",COHORT="$COHORT",TAG="$TAG",NUM_TRIALS="$NUM_TRIALS",PARALLEL_TRIALS="$PARALLEL_TRIALS",STAGE="$STAGE",DEVICE="$DEVICE",CHECKPOINT="${CHECKPOINT:-}",OVERWRITE="${OVERWRITE:-0}",RESUME="${RESUME:-0}",MAX_PATIENTS="${MAX_PATIENTS:-}",N_EPOCHS="${N_EPOCHS:-}" \
    "$PROJECT_ROOT/slurm/note_transformer_job.sh"
