#!/bin/bash
#SBATCH --account=sua294
#SBATCH --partition=nairr-gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
# with_openpi_server.sh on SDSC Expanse, for one H100:
#
#   cd ~/resfit/code/<checkout>; CONFIG=pi0_libero CHECKPOINT=~/resfit/checkpoints/<policy> \
#       sbatch --job-name=<name> --output=$HOME/resfit/logs/%x-%j.out slurm/expanse.sh \
#       bash slurm/train_libero.sh {port} ~/resfit/runs/<run> libero_90/2 seed=1 [more config overrides]
#
# For more GPUs: --gpus=h100:3 --cpus-per-task=54 --mem=300G. Whole nodes (4 GPUs, partition nairr-gpu) wait longer.
#
# ~/resfit holds bin/uv, wandb_key, datasets/local/libero_90/<task> and checkpoints. Home has 100 GB, too little for the
# training states, and the compute nodes mount no other shared disk. So a run's state stays on the node, and a job that
# is interrupted starts over (unless STATE_DIR points to home). Runs take well under the 2-day limit, and these jobs are not preempted.
set -euo pipefail

export UV=$HOME/resfit/bin/uv HF_LEROBOT_HOME=$HOME/resfit/datasets
export LOCAL=/scratch/$USER/job_$SLURM_JOB_ID
export STATE_DIR=${STATE_DIR:-$LOCAL/state}
WANDB_API_KEY=$(cat "$HOME/resfit/wandb_key")
export WANDB_API_KEY
exec bash slurm/with_openpi_server.sh "$@"
