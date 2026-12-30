#!/bin/bash
# Make a starting policy for comparing with PLD on its eight libero_90 tasks. PLD's own pi0 is not released, and the
# public one solves almost none of them. This finetunes the public pi0 on the tasks' demos, tests every checkpoint, and
# keeps the one whose success rates are closest to where PLD's curves begin, as <out dir>/pi0_libero90.
#
#   START_SERVER=0 CONFIG=pi0_libero CHECKPOINT=<public pi0_libero> sbatch --gres=gpu:1 --constraint=hopper \
#       --time=5:00:00 --output=<dir>/%x-%j.out slurm/with_openpi_server.sh bash slurm/finetune_pi0_libero90.sh <out dir>
#
# HF_LEROBOT_HOME must hold the converted demos of the eight tasks. An interrupted job starts over.
set -euo pipefail

out=$1
: "${HF_LEROBOT_HOME:?}"
tasks=(libero_90/{1,2,17,21,33,34,46,47})
public=$LOCAL/checkpoints/pi0_libero
work=$LOCAL/finetune/$SLURM_JOB_ID
rm -rf "$work"
mkdir -p "$work" "$out"
rm -rf "$out/screen" "$out/base50"

# evaluate <checkpoint> <episodes> <output dir> <task>...
evaluate() {
  local checkpoint=$1 episodes=$2 results=$3 port i workers=()
  shift 3
  port=$(python -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
  PYTHONPATH=$OPENPI_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false "$OPENPI_PYTHON" -m resfit.openpi.serve_policy \
    --config pi0_libero --checkpoint "$checkpoint" --port "$port" --warmup-batch-sizes 1 2 4 8 12 > "$work/server.log" 2>&1 &
  server=$!
  until curl -sf "127.0.0.1:$port/healthz" > /dev/null; do
    kill -0 "$server" || { tail -n 40 "$work/server.log"; exit 1; }
    sleep 2
  done
  for i in 0 1; do
    python -m resfit.libero.scripts.evaluate_base_policy --port "$port" --tasks "$@" --shard "$i/2" \
      --num-episodes "$episodes" --output-dir "$results" &
    workers+=($!)
  done
  for i in "${workers[@]}"; do wait "$i"; done
  kill "$server"
  wait "$server" || true
}
trap 'kill $server 2> /dev/null || true; rm -rf "$work"' EXIT

echo "checking that this node can run evaluations $(date)"
evaluate "$public" 10 "$work/check" libero_90/33 libero_90/46  # one episode per environment

echo "finetuning $(date)"
PYTHONPATH=$OPENPI_PATH:$PWD/third_party/openpi XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 "$OPENPI_PYTHON" \
  -m resfit.openpi.finetune_libero --checkpoint "$public" --demos "$HF_LEROBOT_HOME/local" --tasks "${tasks[@]}" \
  --work-dir "$work"

for checkpoint in $(ls "$work/checkpoints" | sort -n); do
  echo "testing step $checkpoint $(date)"
  evaluate "$work/checkpoints/$checkpoint" 20 "$out/screen/$checkpoint" "${tasks[@]}"
done

best=$(python - "$out/screen" <<'PY'
import json
import sys
from pathlib import Path

curves = json.loads(Path("docs/libero_pi05/published_curves.json").read_text())["PLD"]["curves"]
start = {int(task): curve[0][1] for task, curve in curves.items()}
print("PLD starts at", start, file=sys.stderr)
distance = {}
for step in sorted(Path(sys.argv[1]).iterdir(), key=lambda p: int(p.name)):
    ours = {task: json.loads((step / f"libero_90_{task}.json").read_text())["success_rate"] for task in start}
    distance[step.name] = sum(abs(ours[task] - start[task]) for task in start) / len(start)
    print(f"step {step.name}: mean distance {distance[step.name]:.3f}, success {ours}", file=sys.stderr)
print(min(distance, key=distance.get))
PY
)
echo "keeping step $best $(date)"
echo "$best" > "$out/step.txt"
rsync -a --delete "$work/checkpoints/$best/" "$out/pi0_libero90/"
evaluate "$work/checkpoints/$best" 50 "$out/base50" "${tasks[@]}"
