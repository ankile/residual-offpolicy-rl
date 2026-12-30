#!/usr/bin/env bash
#SBATCH --account=iris
#SBATCH --partition=iris,iris-hi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
# Train a residual RL policy on node-local disk:
#
#   sbatch --output=<dir>/%x-%j.out slurm/train_rl.sh <commit> <config_name> [hydra overrides...]
#
# The commit must be pushed. Code, environment, dataset, and caches stay on the node's local disk ($LOCAL),
# because the shared filesystem is slow for everyone when jobs train from it.
set -euo pipefail

main() {
  local commit=$1 config_name=$2
  shift 2
  local LOCAL=${LOCAL:-/scr/$USER/resfit}
  local code=$LOCAL/code/$commit dataset
  RUN_DIR=$LOCAL/rl/${SLURM_JOB_ID:?}
  local run_dir=$RUN_DIR
  mkdir -p "$LOCAL/code" "$run_dir"
  trap 'rm -rf "$RUN_DIR"' EXIT
  echo "host $(hostname), job $SLURM_JOB_ID, commit $commit, config $config_name, overrides: $*, started $(date)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

  export PATH=/iris/u/$USER/.local/bin:$PATH
  export UV_CACHE_DIR=$LOCAL/uv-cache UV_PYTHON_INSTALL_DIR=$LOCAL/uv-python UV_PYTHON_PREFERENCE=only-managed UV_FROZEN=1
  export HF_HOME=$LOCAL/huggingface HF_LEROBOT_HOME=$LOCAL/huggingface/lerobot HF_TOKEN_PATH=/iris/u/$USER/.cache/huggingface/token
  export WANDB_BASE_URL=https://api.wandb.ai WANDB_DIR=$run_dir WANDB_CACHE_DIR=$LOCAL/wandb-cache WANDB_DATA_DIR=$run_dir
  export CACHE_DIR=$run_dir MUJOCO_GL=egl PYTHONUNBUFFERED=1
  (
    flock 9  # share lock with slurm/train_bc.sh so concurrent jobs on the same node set up one at a time
    if [ ! -d "$code" ]; then
      rm -rf "$code.tmp"
      git clone -q https://github.com/ankile/residual-offpolicy-rl.git "$code.tmp"
      git -C "$code.tmp" checkout -q --detach "$commit"
      git -C "$code.tmp" submodule update -q --init --depth 1
      mv "$code.tmp" "$code"
    fi
    cd "$code"
    uv sync -q
    dataset=$(uv run python - "$config_name" "$@" <<'EOF'
import sys
from hydra import compose, initialize_config_module
import resfit.rl_finetuning.config.residual_td3  # noqa: F401
config_name = sys.argv[1]
overrides = [a for a in sys.argv[2:] if not a.startswith("hydra.")]
with initialize_config_module(version_base=None, config_module="resfit.rl_finetuning.config"):
    cfg = compose(config_name=config_name, overrides=overrides)
print(cfg.offline_data.name)
EOF
)
    local info_json=$HF_LEROBOT_HOME/$dataset/meta/info.json
    if [ ! -f "$info_json" ] || [ -d "$HF_LEROBOT_HOME/${dataset}_v30" ] || ! grep -q '"codebase_version"[[:space:]]*:[[:space:]]*"v3\.0"' "$info_json"; then
      rm -rf "$HF_LEROBOT_HOME/$dataset" "$HF_LEROBOT_HOME/${dataset}_v30" "$HF_LEROBOT_HOME/${dataset}_old"
      uv run python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id="$dataset" --push-to-hub=false
      rm -rf "$HF_LEROBOT_HOME/${dataset}_old"
    fi
  ) 9> "$LOCAL/bc-setup.lock"
  echo "setup finished $(date)"

  cd "$code"
  rm -rf "$run_dir"/run_* "$run_dir"/offline_buffer_cache "$run_dir"/online_buffer_cache "$run_dir"/hydra
  uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name="$config_name" \
    "hydra.run.dir=$run_dir/hydra" \
    "$@"
  echo "finished $(date)"
}

# Read the whole script before running it, so that editing the file cannot affect running jobs.
main "$@"
exit
