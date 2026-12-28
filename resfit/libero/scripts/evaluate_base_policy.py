"""Success rate of an openpi policy per LIBERO task, to choose tasks for residual finetuning.

    uv run python -m resfit.libero.scripts.evaluate_base_policy --suites libero_90 libero_10 --output-dir <dir>

Needs a running `resfit.openpi.serve_policy`. Each task runs from the benchmark's fixed initial states and writes
<output-dir>/<suite>_<index>.json; tasks that already have a result are skipped, so an interrupted sweep can resume.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from resfit.libero.environments.libero import create_vectorized_env, get_benchmark, get_task
from resfit.openpi.policy import OpenPIPolicy


def evaluate(task_name: str, args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    env = create_vectorized_env(
        task_name, args.num_envs, seed=args.seed, num_eval_episodes=args.num_episodes, debug=args.debug
    )
    policy = OpenPIPolicy(args.host, args.port, get_task(task_name).language, args.replan_steps)

    # Episode j of environment i starts from initial state i + j * num_envs.
    episodes: list[list[dict]] = [[] for _ in range(args.num_envs)]
    target = [len(range(i, args.num_episodes, args.num_envs)) for i in range(args.num_envs)]
    obs, _ = env.reset()
    while any(len(done) < n for done, n in zip(episodes, target, strict=True)):
        obs, _, terminated, truncated, info = env.step(policy.select_action(obs).numpy())
        finished = (terminated | truncated).nonzero().flatten().tolist()
        policy.reset(env_ids=finished)
        for i in finished:
            if len(episodes[i]) < target[i]:
                episodes[i].append(
                    {
                        "init_state": i + len(episodes[i]) * args.num_envs,
                        "success": bool(info["final_info"]["success"][i]),
                        "steps": int(info["final_info"]["episode_steps"][i]),
                    }
                )
    env.close()

    flat = sorted((e for done in episodes for e in done), key=lambda e: e["init_state"])
    return {
        "task": task_name,
        "language": get_task(task_name).language,
        "success_rate": sum(e["success"] for e in flat) / len(flat),
        "num_episodes": len(flat),
        "replan_steps": args.replan_steps,
        "seconds": time.perf_counter() - start,
        "episodes": flat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="*", default=[], help='e.g. "libero_90/37"')
    parser.add_argument("--suites", nargs="*", default=[], help="evaluate all tasks of these suites")
    parser.add_argument("--shard", default="0/1", help='"i/n": evaluate every n-th task, starting from the i-th')
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true", help="run the environments in this process")
    args = parser.parse_args()

    tasks = args.tasks + [f"{suite}/{i}" for suite in args.suites for i in range(get_benchmark(suite)().n_tasks)]
    shard, num_shards = map(int, args.shard.split("/"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task_name in tasks[shard::num_shards]:
        path = args.output_dir / f"{task_name.replace('/', '_')}.json"
        if path.exists():
            continue
        result = evaluate(task_name, args)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(result, indent=1))
        tmp_path.rename(path)
        print(
            f"{task_name:18s} {result['success_rate']:6.1%} of {result['num_episodes']} "
            f"({result['seconds']:.0f}s)  {result['language']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
