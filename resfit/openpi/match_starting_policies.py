"""Make a starting policy for each of PLD's eight libero_90 tasks that succeeds about as often as PLD's does.

PLD's own pi0 is not released, and the public one solves almost none of these tasks. This finetunes the public pi0 on
the tasks' demos, tests early checkpoints, and picks one per task: the tasks are learned at very different speeds, so
no single checkpoint is close to PLD on all of them. Runs on several GPUs of a node, in the LIBERO environment:

    START_SERVER=0 CONFIG=pi0_libero CHECKPOINT=<public pi0_libero> sbatch <3 GPUs> slurm/expanse.sh \
        python -m resfit.openpi.match_starting_policies --out <results dir> --policies <checkpoints dir>

HF_LEROBOT_HOME must hold the tasks' converted demos. Writes <policies>/pi0_libero90_step<step> for the chosen steps,
<out>/chosen.json (task -> step) and <out>/base50/*.json, the 50-episode test of each task's chosen policy.
"""

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).parents[2]
SAVE_INTERVAL = 50
TRAIN_STEPS = 1500
COARSE_STEPS = (100, 200, 300, 400, 500, 750, 1000, 1250, 1500)
WORKERS_PER_GPU = 3


def pld_starts() -> dict[int, float]:
    curves = json.loads((REPO / "docs/libero_pi05/published_curves.json").read_text())["PLD"]["curves"]
    return {int(task): curve[0][1] for task, curve in curves.items()}


def finetune(public: Path, tasks: list[int], work: Path, gpus: int) -> Path:
    gpus = 2 ** int(math.log2(gpus))  # must divide the batch of 32
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus))),
        "PYTHONPATH": f"{os.environ['OPENPI_PATH']}:{REPO / 'third_party/openpi'}",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92",
    }
    demos = Path(os.environ["HF_LEROBOT_HOME"]) / "local"
    command = [os.environ["OPENPI_PYTHON"], "-m", "resfit.openpi.finetune_libero", "--checkpoint", public]
    command += ["--demos", demos, "--tasks", *(f"libero_90/{i}" for i in tasks), "--work-dir", work]
    command += ["--steps", TRAIN_STEPS, "--save-interval", SAVE_INTERVAL]
    subprocess.run(list(map(str, command)), env=env, check=True)
    return work / "checkpoints"


def test_checkpoint(checkpoint: Path, tasks: list[int], episodes: int, out: Path, gpu: int) -> None:
    """Success of one checkpoint on some tasks, with its own policy server on one GPU."""
    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    out.mkdir(parents=True, exist_ok=True)
    command = [os.environ["OPENPI_PYTHON"], "-m", "resfit.openpi.serve_policy", "--config", "pi0_libero"]
    command += ["--checkpoint", checkpoint, "--port", port, "--warmup-batch-sizes", 1, 2, 4, 8, 12]
    server_env = env | {"PYTHONPATH": os.environ["OPENPI_PATH"], "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    with open(out / "server.log", "w") as log:
        server = subprocess.Popen(list(map(str, command)), env=server_env, stdout=log, stderr=log)
    while subprocess.run(["curl", "-sf", "-o", "/dev/null", f"127.0.0.1:{port}/healthz"]).returncode != 0:
        assert server.poll() is None, f"the policy server died, see {out / 'server.log'}"
        time.sleep(2)

    shards = min(WORKERS_PER_GPU, len(tasks))
    command = [sys.executable, "-m", "resfit.libero.scripts.evaluate_base_policy", "--port", port]
    command += ["--tasks", *(f"libero_90/{i}" for i in tasks), "--num-episodes", episodes, "--output-dir", out]
    workers = [
        subprocess.Popen([*map(str, command), "--shard", f"{i}/{shards}"], env=env, stderr=subprocess.DEVNULL)
        for i in range(shards)
    ]
    codes = [worker.wait() for worker in workers]
    server.terminate()
    server.wait()
    assert not any(codes), f"testing {checkpoint} failed"


def test_all(jobs: dict[int, list[int]], checkpoints: Path, episodes: int, out: Path, gpus: int) -> dict:
    """Test {step: tasks} on all GPUs. Returns {task: {step: success rate}}."""

    def run(step: int) -> None:
        gpu = int(threading.current_thread().name.split("_")[-1])  # one thread per GPU, named gpu_0, gpu_1, ...
        test_checkpoint(checkpoints / str(step), jobs[step], episodes, out / str(step), gpu)

    with ThreadPoolExecutor(gpus, thread_name_prefix="gpu") as pool:
        list(pool.map(run, sorted(jobs)))
    success = defaultdict(dict)
    for step, tasks in sorted(jobs.items()):
        for task in tasks:
            success[task][step] = json.loads((out / str(step) / f"libero_90_{task}.json").read_text())["success_rate"]
    return success


def candidates(success: dict[int, float], target: float) -> list[int]:
    """The two tested steps between which success first passes the target, and the saved step halfway."""
    steps = [0, *sorted(success)]
    end = next((i for i in range(1, len(steps)) if success[steps[i]] >= target), len(steps) - 1)
    low, high = steps[end - 1], steps[end]
    middle = round((low + high) / 2 / SAVE_INTERVAL) * SAVE_INTERVAL
    return [step for step in (low, middle, high) if step > 0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    local = Path(os.environ["LOCAL"])
    gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.splitlines())
    starts = pld_starts()
    print(f"PLD starts at {starts}; {gpus} GPUs", flush=True)

    checkpoints = finetune(local / "checkpoints/pi0_libero", list(starts), local / "finetune", gpus)
    coarse = test_all({step: list(starts) for step in COARSE_STEPS}, checkpoints, 20, args.out / "coarse", gpus)
    jobs = defaultdict(list)
    for task, target in starts.items():
        print(f"task {task}, PLD starts at {target}, 20 episodes: {coarse[task]}", flush=True)
        for step in candidates(coarse[task], target):
            jobs[step].append(task)
    fine = test_all(jobs, checkpoints, 50, args.out / "fine", gpus)

    chosen = {}
    (args.out / "base50").mkdir()
    for task, target in starts.items():
        chosen[task] = step = min(fine[task], key=lambda step: abs(fine[task][step] - target))
        print(f"task {task}, PLD starts at {target}, 50 episodes: {fine[task]}, chosen step {step}", flush=True)
        shutil.copy(args.out / "fine" / str(step) / f"libero_90_{task}.json", args.out / "base50")
    for step in sorted(set(chosen.values())):
        shutil.copytree(checkpoints / str(step), args.policies / f"pi0_libero90_step{step}")
    (args.out / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n")


if __name__ == "__main__":
    main()
