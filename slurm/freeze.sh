#!/bin/bash
# Clone the current commit to shared storage for SLURM jobs, which read the code while they run. Prints the path.
set -euo pipefail
commit=$(git rev-parse --short HEAD)
code=${FROZEN_CODE_DIR:-/iris/u/$USER/train/code}/resfit-$commit
if [ ! -d "$code" ]; then
  git clone -q --no-checkout "$(git rev-parse --git-common-dir)" "$code"
  git -C "$code" checkout -q --detach "$commit"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$code" submodule update -q --init --depth 1
fi
echo "$code"
