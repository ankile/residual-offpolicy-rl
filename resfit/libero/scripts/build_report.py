# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# SPDX-License-Identifier: CC-BY-NC-4.0

"""Build docs/libero_pi05/index.html from the training runs: python -m resfit.libero.scripts.build_report --root <dir> --cache <dir>

<dir> holds what the SLURM jobs write, where <run> is a task index, plus "-pi0" when training started from the public
pi0 or "-matched" when it started from a policy of `resfit.openpi.match_starting_policies` (<out> is <dir>/pi0_libero90):
logs/resfit-l90-<run>-<job>.out, runs/libero_90_<run>-seed1/final_eval.json (runs/libero_90_<run>-nodemo-seed1 without
demos), sweep/*.json (pi0.5, 20 episodes per task), base50/*.json (pi0.5, 50 episodes) and base50_pi0*/*.json (pi0, 50
episodes; replan20 is DSRL's setting). Training rollouts come from W&B.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import wandb

DOCS = Path(__file__).parents[3] / "docs" / "libero_pi05"
WANDB_PROJECT = "self-improving/libero-pi05-residual-td3"
# Policy a run started from (base_policy.pretrained_path) -> its name in the report, the suffix of its runs
MODELS = {"pi05_libero": ("pi0.5", ""), "pi0_libero": ("pi0", "-pi0"), "pi0_libero90": ("pi0_libero90", "-matched")}
WARMUP_STEPS = 10_000  # base policy steps with random residuals, collected before training step 0
TOTAL_STEPS = 200_000
WINDOW = 100  # training episodes per rolling success rate, as in PLD
MIN_EPISODES = 20  # the first windows are shorter


def started(root: Path, run_name: str) -> bool:
    """Whether the task's newest job got past loading. Simulators also print tracebacks on exit, so check for training."""
    logs = sorted((root / "logs").glob(f"resfit-l90-{run_name}-[0-9]*.out"), key=lambda p: int(p.stem.split("-")[-1]))
    return bool(logs) and "Warm-up" in logs[-1].read_text(errors="replace")


def read_run(run) -> dict:
    """Evaluations and training success of one W&B run. A preempted job's log is overwritten, but W&B keeps it all."""
    n = run.config["eval_num_episodes"]
    evals = {
        x["_step"]: round(x["eval/success_rate"] * n)
        for x in run.scan_history(keys=["_step", "eval/success_rate"], page_size=1_000)
    }
    return {
        "step": run.summary.get("_step", 0),
        "running": run.state == "running",
        "demos": run.config["algo"]["offline_fraction"] > 0,
        "evals": [[step + WARMUP_STEPS, successes, n] for step, successes in sorted(evals.items())],
        "rolling": rolling_success(run),
        "wandb": run.url,
    }


def read_cached(run, cache: Path) -> dict:
    """`read_run`, kept on disk for runs that have stopped. A resumed run has a new heartbeat, so it is read again."""
    path = cache / f"{run.id}-{run.heartbeatAt}.json"
    if run.state == "running":
        return read_run(run)
    if not path.exists():
        path.write_text(json.dumps(read_run(run)))
    return json.loads(path.read_text())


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


def read_final(path: Path) -> dict | None:
    """[successes, episodes] of pi0.5 or pi0 alone and with the residual, once the run's final test is done."""
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return {k: [round(d[k]["success_rate"] * d["num_episodes"]), d["num_episodes"]] for k in ("base", "residual")}


def read_base(root: Path, index: int, model: str) -> list | None:
    """[successes, episodes] of the starting policy alone, from the largest measurement there is."""
    pi0 = "base50_pi0_replan20" if index == 57 else "base50_pi0"  # task 57 is run as DSRL does, the others as pi0.5
    directories = {"pi05_libero": ("base50", "sweep"), "pi0_libero": (pi0,), "pi0_libero90": ("pi0_libero90/base50",)}
    for directory in directories[model]:
        path = root / directory / f"libero_90_{index}.json"
        if path.exists():
            d = json.loads(path.read_text())
            return [round(d["success_rate"] * d["num_episodes"]), d["num_episodes"]]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs="+", required=True, help="libero_90 task indices, in display order")
    parser.add_argument("--pi0-tasks", type=int, nargs="*", default=[], help="tasks trained from pi0 instead of pi0.5")
    parser.add_argument("--matched-tasks", type=int, nargs="*", default=[], help="tasks trained from pi0_libero90_step<n>")
    parser.add_argument("--cache", type=Path, required=True, help="where to keep what was read of stopped W&B runs")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    sweep = [json.loads(p.read_text()) for p in sorted((args.root / "sweep").glob("*.json"))]
    sweep = [{k: d[k] for k in ("task", "language", "success_rate", "num_episodes")} for d in sweep]
    language = {d["task"]: d["language"] for d in sweep}
    runs = list(wandb.Api().runs(WANDB_PROJECT, order="+created_at"))
    with ThreadPoolExecutor(8) as pool:
        histories = list(pool.map(lambda run: read_cached(run, args.cache), runs))

    tasks = []
    chosen = zip(MODELS, (args.tasks, args.pi0_tasks, args.matched_tasks), strict=True)
    for index, model in [(index, model) for model, indices in chosen for index in indices]:
        name = f"libero_90/{index}"
        label, suffix = MODELS[model]
        run_name = f"{index}{suffix}"
        # Show the attempt that got furthest; the others are restarts after a preemption.
        all_attempts = [
            h
            for run, h in zip(runs, histories, strict=True)
            if run.config["task"] == name and run.config["base_policy"]["pretrained_path"].split("_step")[0] == model
        ]
        all_attempts.sort(key=lambda h: h["step"], reverse=True)
        attempts = [h for h in all_attempts if h["demos"]]
        task = {"index": index, "language": language[name], "evals": [], "rolling": [], "step": None, "final": None}
        task["model"] = label
        task |= attempts[0] if attempts else {"warming_up": started(args.root, run_name)}
        task["other_attempts"] = attempts[1:]
        task["no_demos"] = next((h for h in all_attempts if not h["demos"]), None)
        if task["no_demos"]:
            path = args.root / "runs" / f"libero_90_{run_name}-nodemo-seed1" / "final_eval.json"
            task["no_demos"]["final"] = read_final(path)
        task["base"] = read_base(args.root, index, model)
        task["final"] = read_final(args.root / "runs" / f"libero_90_{run_name}-seed1" / "final_eval.json")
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
        others = [(a["step"], [e[1] for e in a["evals"]]) for a in t["other_attempts"]]
        evals = [e[1] for e in t["evals"]]
        print(t["index"], t["model"], t["base"], "step", t["step"], "evals", evals, "final", t["final"], "other", others)
        if t["no_demos"]:
            print("  without demos: step", t["no_demos"]["step"], "evals", [e[1] for e in t["no_demos"]["evals"]])


if __name__ == "__main__":
    main()
