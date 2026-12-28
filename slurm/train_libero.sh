#!/bin/bash
# Residual finetuning of one LIBERO task: convert its demonstrations if needed, train, then compare the final residual
# with the base policy on 200 episodes. Runs next to a policy server:
#
#   sbatch --gres=gpu:a40:1 --output=<dir>/%x-%j.out slurm/with_openpi_server.sh \
#       bash slurm/train_libero.sh {port} <run dir> libero_90/0 seed=1 [more config overrides]
#
# HF_LEROBOT_HOME (converted demonstrations) must be set. A requeued job starts over, but reuses the replay buffers
# that were already collected in the run directory.
set -euo pipefail

port=$1 run_dir=$2 task=$3
shift 3
: "${HF_LEROBOT_HOME:?}"
export CACHE_DIR=$run_dir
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
  "task=$task" "base_policy.port=$port" "hydra.run.dir=$run_dir/hydra" "$@"

checkpoint=$(ls -t "$run_dir"/run_*/models/latest.pt | head -1)
python -m resfit.libero.scripts.evaluate_residual --checkpoint "$checkpoint" --port "$port" \
  --output "$run_dir/final_eval.json"
