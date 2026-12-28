# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# SPDX-License-Identifier: CC-BY-NC-4.0

"""Build docs/libero_pi05/index.html from the training runs: python -m resfit.libero.scripts.build_report --root <dir>

<dir> holds what the SLURM jobs write: logs/resfit-l90-<task>-<job>.out, runs/libero_90_<task>-seed1/final_eval.json,
sweep/*.json (20 episodes per task) and base50/*.json (50 episodes per task). Training rollouts come from W&B.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import wandb

DOCS = Path(__file__).parents[3] / "docs" / "libero_pi05"
WANDB_PROJECT = "self-improving/libero-pi05-residual-td3"
WARMUP_STEPS = 10_000  # base policy steps with random residuals, collected before training step 0
TOTAL_STEPS = 200_000
WINDOW = 100  # training episodes per rolling success rate, as in PLD
MIN_EPISODES = 20  # the first windows are shorter


def read_log(path: Path) -> dict:
    """Current step and the success rate of every evaluation in a training log."""
    step, evals = None, []
    text = path.read_text(errors="replace").replace("\r", "\n")
    for line in text.split("\n"):
        if m := re.match(r"\[(\d+)\]", line):
            step = int(m[1])
        if m := re.search(r"Evaluating \d+ episodes: ([✓✗]+)Done", line):
            evals.append([10_000 * len(evals) + WARMUP_STEPS, m[1].count("✓"), len(m[1])])
    # Simulator processes also print tracebacks on exit, so only a run that never trained counts as failed.
    return {"step": step, "evals": evals, "warming_up": step is None and "Traceback" not in text}


def rolling_success(run) -> list:
    """[environment step, success over the last WINDOW training episodes], thinned to one point per 2,000 steps."""
    keys = ["_step", "training/episode_return"]
    episodes = [(x["_step"], x["training/episode_return"] > 0) for x in run.scan_history(keys=keys, page_size=10_000)]
    points = {}
    for i in range(MIN_EPISODES, len(episodes) + 1):
        step = episodes[i - 1][0]
        window = [success for _, success in episodes[max(0, i - WINDOW) : i]]
        points[step // 2000] = [step + WARMUP_STEPS, round(sum(window) / len(window), 3)]
    return list(points.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs="+", required=True, help="libero_90 task indices, in display order")
    args = parser.parse_args()

    sweep = [json.loads(p.read_text()) for p in sorted((args.root / "sweep").glob("*.json"))]
    sweep = [{k: d[k] for k in ("task", "language", "success_rate", "num_episodes")} for d in sweep]
    language = {d["task"]: d["language"] for d in sweep}
    # One run per task: the newest that got as far as training.
    wandb_runs = {}
    for run in wandb.Api().runs(WANDB_PROJECT, order="+created_at"):
        wandb_runs[run.config["task"]] = run

    tasks = []
    for index in args.tasks:
        name = f"libero_90/{index}"
        task = {"index": index, "language": language[name], "evals": [], "rolling": [], "step": None, "final": None}
        base = args.root / "base50" / f"libero_90_{index}.json"
        if not base.exists():
            base = args.root / "sweep" / f"libero_90_{index}.json"
        base = json.loads(base.read_text())
        task["base"] = [round(base["success_rate"] * base["num_episodes"]), base["num_episodes"]]
        logs = sorted((args.root / "logs").glob(f"resfit-l90-{index}-*.out"), key=lambda p: int(p.stem.split("-")[-1]))
        if logs:
            task |= read_log(logs[-1])
        if name in wandb_runs:
            task["rolling"] = rolling_success(wandb_runs[name])
            task["wandb"] = wandb_runs[name].url
        final = args.root / "runs" / f"libero_90_{index}-seed1" / "final_eval.json"
        if final.exists():
            d = json.loads(final.read_text())
            task["final"] = {
                k: [round(d[k]["success_rate"] * d["num_episodes"]), d["num_episodes"]] for k in ("base", "residual")
            }
        tasks.append(task)

    data = {
        "updated": datetime.now().strftime("%-d %B %Y, %H:%M"),
        "warmup": WARMUP_STEPS,
        "total": TOTAL_STEPS,
        "tasks": tasks,
        "sweep": sweep,
        "published": json.loads((DOCS / "published_curves.json").read_text()),
    }
    (DOCS / "results.json").write_text(json.dumps({k: v for k, v in data.items() if k != "published"}, indent=1) + "\n")
    page = (DOCS / "template.html").read_text().replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    (DOCS / "index.html").write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n' + page)
    for t in tasks:
        print(t["index"], "base", t["base"], "step", t["step"], "evals", [e[1] for e in t["evals"]], "final", t["final"])


if __name__ == "__main__":
    main()
