"""Compare a trained residual agent with its base policy, on more episodes than the evaluations during training.

    uv run python -m resfit.libero.scripts.evaluate_residual --checkpoint <run dir>/models/latest.pt

Both run through the same environments from the same initial states. Prefer latest.pt for reporting: best.pt was
selected by its evaluation score, which makes that score optimistic.
"""

from __future__ import annotations

import argparse
import json
import math

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from omegaconf import OmegaConf

from resfit.rl_finetuning.config.residual_td3 import ResidualTD3LiberoConfig
from resfit.rl_finetuning.off_policy.rl.q_agent import QAgent
from resfit.rl_finetuning.utils.evaluate_dexmg import run_dexmg_evaluation
from resfit.rl_finetuning.utils.setup import load_base_policy, make_env, make_normalizers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-episodes", type=int, default=200)
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", help="write the results to this JSON file")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, weights_only=False)
    cfg = OmegaConf.merge(OmegaConf.structured(ResidualTD3LiberoConfig), checkpoint["config"])
    cfg.base_policy.port = args.port
    cfg.eval_num_episodes = args.num_episodes
    device = torch.device(cfg.agent.device)

    stats = LeRobotDatasetMetadata(cfg.offline_data.name).stats
    action_scaler, state_standardizer = make_normalizers(cfg, stats, device)
    env = make_env(
        cfg,
        num_envs=args.num_envs,
        evaluation=True,
        base_policy=load_base_policy(cfg, device),
        action_scaler=action_scaler,
        state_standardizer=state_standardizer,
        device=str(device),
    )
    agent = QAgent(
        obs_shape=env.observation_space[cfg.rl_camera[0]].shape[1:],
        prop_shape=(env.observation_space["observation.state"].shape[1],),
        action_dim=env.action_space.shape[1],
        rl_cameras=list(cfg.rl_camera),
        cfg=cfg.agent,
        residual_actor=True,
    )

    # A new agent's residual is zero (actor_last_layer_init_scale=0), so it is exactly the base policy.
    assert cfg.agent.actor.actor_last_layer_init_scale == 0.0
    results = {"task": cfg.task, "global_step": checkpoint["global_step"], "num_episodes": args.num_episodes}
    for name in ("base", "residual"):
        if name == "residual":
            agent.load_state_dict(checkpoint["agent_state_dict"])
        metrics = run_dexmg_evaluation(env=env, agent=agent, num_episodes=args.num_episodes, device=device)
        rate = metrics["eval/success_rate"]
        results[name] = {
            "success_rate": rate,
            "standard_error": math.sqrt(rate * (1 - rate) / args.num_episodes),
            "mean_successful_episode_length": metrics["eval/mean_successful_episode_length"],
        }
    env.close()
    print(json.dumps(results, indent=1))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
