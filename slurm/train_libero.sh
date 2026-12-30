#!/bin/bash
# Residual finetuning of one LIBERO task: convert its demonstrations if needed, train, then compare the final residual
# with the base policy on 200 episodes. Runs next to a policy server:
#
#   sbatch --gres=gpu:a40:1 --output=<dir>/%x-%j.out slurm/with_openpi_server.sh \
#       bash slurm/train_libero.sh {port} <run dir> libero_90/0 seed=1 [more config overrides]
#
# HF_LEROBOT_HOME (converted demonstrations) must be set. STATE_DIR (default <run dir>/state) receives about 17 GB to
# continue interrupted runs from. A preempted job continues from its last evaluation when Slurm
# requeues it. The job also requeues itself shortly before its time limit, so a long training can run in short jobs
# (e.g. --time=7:30:00), which start sooner.
set -euo pipefail

port=$1 run_dir=$2 task=$3
shift 3
: "${HF_LEROBOT_HOME:?}"
state_dir=${STATE_DIR:-$run_dir/state}
# Checkpoints go to the run directory; the replay buffers (about 16 GB) stay on the node's local disk.
export CACHE_DIR=$run_dir BUFFER_CACHE_DIR=$LOCAL/buffers/$SLURM_JOB_ID
rm -rf "$BUFFER_CACHE_DIR"
(
  sleep $((SLURM_JOB_END_TIME - $(date +%s) - 120))
  echo "time limit reached, requeueing $(date)"
  scontrol requeue "$SLURM_JOB_ID"
) &
trap 'rm -rf "$BUFFER_CACHE_DIR"; kill $!' EXIT
mkdir -p "$run_dir" "$HF_LEROBOT_HOME/local"

(
  flock 9
  if [ ! -d "$HF_LEROBOT_HOME/local/$task" ]; then
    # Converting writes thousands of small files, so do it on the node's local disk and copy the result.
    staging=$(mktemp -d "$LOCAL/convert.XXXXXX")
    HF_LEROBOT_HOME=$staging python -m resfit.libero.dataset.convert_libero_to_lerobot --task "$task"
    mkdir -p "$(dirname "$HF_LEROBOT_HOME/local/$task")"
    rsync -a --delete "$staging/local/$task/" "$HF_LEROBOT_HOME/local/$task.copying/"
    mv "$HF_LEROBOT_HOME/local/$task.copying" "$HF_LEROBOT_HOME/local/$task"
    rm -r "$staging"
  fi
) 9> "$HF_LEROBOT_HOME/local/${task//\//_}.lock"

python -m resfit.rl_finetuning.scripts.train_residual_td3 --config-name=residual_td3_libero_config \
  "task=$task" "base_policy.port=$port" "hydra.run.dir=$run_dir/hydra" \
  "state_dir=$state_dir" "$@"

checkpoint=$(ls -t "$run_dir"/run_*/models/latest.pt | head -1)
python -m resfit.libero.scripts.evaluate_residual --checkpoint "$checkpoint" --port "$port" \
  --output "$run_dir/final_eval.json"
rm -r "$state_dir"
