#!/bin/bash
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
# Start an openpi policy server on this node, then run a command in the LIBERO environment on the same GPU:
#
#   sbatch --gres=gpu:a40:1 --output=<dir>/%x-%j.out slurm/with_openpi_server.sh \
#       python -m resfit.libero.scripts.evaluate_base_policy --port {port} --tasks libero_90/0 --output-dir <dir>
#
# {port} in the command is replaced by the server's port. Environments, LIBERO assets and the checkpoint are kept on
# the node's local disk ($LOCAL), because loading them from the shared filesystem is slow for everyone.
#
# Settings: CODE      checkout to run (default: the submission directory; it must not change while jobs run)
#           CONFIG    openpi train config, CHECKPOINT its checkpoint directory
#                     (its last path component is the policy's name, base_policy.pretrained_path in training runs)
#           WARMUP    batch sizes to compile up front
#           START_SERVER=0 only sets up the environments, for commands that start their own servers
set -euo pipefail

main() {
  CODE=${CODE:-$SLURM_SUBMIT_DIR}
  CONFIG=${CONFIG:-pi05_libero}
  CHECKPOINT=${CHECKPOINT:-/iris/u/$USER/.cache/openpi/openpi-assets/checkpoints/pi05_libero}
  WARMUP=${WARMUP:-1 2 4 8 12}
  START_SERVER=${START_SERVER:-1}
  LOCAL=${LOCAL:-/scr/$USER/resfit}
  UV=${UV:-/iris/u/$USER/.local/bin/uv}
  cd "$CODE"
  mkdir -p "$LOCAL/checkpoints"
  echo "host $(hostname), job ${SLURM_JOB_ID:-none}, code $(git rev-parse --short HEAD), started $(date)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

  export UV_CACHE_DIR=$LOCAL/uv-cache UV_PYTHON_INSTALL_DIR=$LOCAL/uv-python UV_PYTHON_PREFERENCE=only-managed
  export LOCAL HF_HOME=$LOCAL/huggingface
  export GIT_LFS_SKIP_SMUDGE=1 MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  # The environments hold only third-party packages, so that all checkouts with the same locks share them.
  local checkpoint=$LOCAL/checkpoints/$(basename "$CHECKPOINT")
  local key openpi_env openpi_path=$CODE:$CODE/third_party/openpi/src:$CODE/third_party/openpi/packages/openpi-client/src
  key=$(cat uv.lock third_party/openpi/uv.lock | sha1sum | cut -c1-10)
  openpi_env=$LOCAL/venvs/openpi-$key
  export UV_PROJECT_ENVIRONMENT=$LOCAL/venvs/libero-$key
  (
    flock 9  # jobs on the same node set up one at a time
    # openpi never uses rerun-sdk, whose wheel needs a newer glibc than some clusters have.
    UV_PROJECT_ENVIRONMENT=$openpi_env "$UV" sync -q --frozen --no-dev --no-install-workspace \
      --no-install-package rerun-sdk --project third_party/openpi
    "$UV" sync -q --frozen --no-install-project --no-default-groups --group libero
    "$UV_PROJECT_ENVIRONMENT/bin/python" - "$LOCAL/libero-assets" <<'PY'
import sys
from pathlib import Path

import resfit.libero  # noqa: F401  (sets the LIBERO config location)
import libero.libero
from huggingface_hub import snapshot_download

snapshot_download("lerobot/libero-assets", repo_type="dataset", local_dir=sys.argv[1])
link = Path(libero.libero.__file__).parent / "assets"
if not link.exists():
    link.symlink_to(sys.argv[1])
PY
    rsync -a "$CHECKPOINT/" "$checkpoint/"
  ) 9> "$LOCAL/setup.lock"
  echo "setup finished $(date)"

  if [ "$START_SERVER" = 0 ]; then
    export OPENPI_PATH=$openpi_path OPENPI_PYTHON=$openpi_env/bin/python
    PATH=$UV_PROJECT_ENVIRONMENT/bin:$PATH "$@"
    echo "finished $(date)"
    return
  fi

  local python=$UV_PROJECT_ENVIRONMENT/bin/python port
  port=$("$python" -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
  # Leave GPU memory to PyTorch and the renderer: allocate on demand instead of 75% up front.
  PYTHONPATH=$openpi_path XLA_PYTHON_CLIENT_PREALLOCATE=false "$openpi_env/bin/python" -m resfit.openpi.serve_policy \
    --config "$CONFIG" --checkpoint "$checkpoint" --port "$port" --warmup-batch-sizes $WARMUP &
  server=$!  # global: the exit trap runs outside of main
  trap 'kill $server 2>/dev/null || true' EXIT
  # Not "localhost": that can mean IPv6 first, where a system service may hold the same port.
  until curl -sf "127.0.0.1:$port/healthz" > /dev/null; do
    kill -0 "$server"  # exits if the server died
    sleep 2
  done
  echo "server ready $(date)"

  PATH=$UV_PROJECT_ENVIRONMENT/bin:$PATH "${@//\{port\}/$port}"
  echo "finished $(date)"
}

# Read the whole script before running it, so that editing the file cannot affect running jobs.
main "$@"
exit
