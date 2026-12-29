"""Build the base policy, normalizers and environments of a residual RL run from its config.

Simulator and policy imports are local to each branch: DexMimicGen and LIBERO live in separate environments.
"""

from __future__ import annotations

import torch

from resfit.rl_finetuning.config.residual_td3 import ResidualTD3DexmgConfig
from resfit.rl_finetuning.utils.normalization import ActionScaler, StateStandardizer
from resfit.rl_finetuning.wrappers.residual_env_wrapper import BasePolicyVecEnvWrapper

# LIBERO evaluations use the same fixture poses in every run (7 is openpi's evaluation seed).
LIBERO_EVAL_SEED = 7


def is_libero(cfg: ResidualTD3DexmgConfig) -> bool:
    return cfg.task.startswith("libero_")


def load_base_policy(cfg: ResidualTD3DexmgConfig, device: torch.device):
    """Return a policy with `select_action(obs)` and `reset(env_ids)`; each environment needs its own instance."""
    if cfg.base_policy.type == "openpi":
        from resfit.libero.environments.libero import get_task
        from resfit.openpi.policy import OpenPIPolicy

        policy = OpenPIPolicy(
            host=cfg.base_policy.host,
            port=cfg.base_policy.port,
            prompt=get_task(cfg.task).language,
            replan_steps=cfg.base_policy.replan_steps,
        )
        served = policy.client.get_server_metadata()["config"]
        assert served == cfg.base_policy.pretrained_path, f"Server runs {served}, not {cfg.base_policy.pretrained_path}"
        return policy

    from resfit.lerobot.policies.act.modeling_act import ACTPolicy
    from resfit.lerobot.utils.load_policy import load_policy, resolve_policy_path

    assert cfg.base_policy.type == "act", f"Unknown base policy type: {cfg.base_policy.type}"
    policy = load_policy(
        resolve_policy_path(
            cfg.base_policy.pretrained_path,
            wt_type=cfg.base_policy.wt_type,
            wt_version=cfg.base_policy.wt_version,
        )
    )
    assert isinstance(policy, ACTPolicy)
    return policy.to(device).eval()


def make_normalizers(
    cfg: ResidualTD3DexmgConfig, dataset_stats: dict, device: torch.device
) -> tuple[ActionScaler, StateStandardizer]:
    action_stats = dataset_stats["action"]
    if cfg.offline_data.action_min is not None:
        action_stats = {"min": list(cfg.offline_data.action_min), "max": list(cfg.offline_data.action_max)}
    action_scaler = ActionScaler.from_dataset_stats(
        action_stats=action_stats,
        action_scale=cfg.agent.actor.action_scale,
        min_range_per_dim=cfg.offline_data.min_action_range,
        device=device,
    )
    state_standardizer = StateStandardizer.from_dataset_stats(
        state_stats=dataset_stats["observation.state"],
        min_std=cfg.offline_data.min_state_std,
        device=device,
    )
    return action_scaler, state_standardizer


def make_env(
    cfg: ResidualTD3DexmgConfig,
    *,
    num_envs: int,
    evaluation: bool,
    base_policy,
    action_scaler: ActionScaler,
    state_standardizer: StateStandardizer,
    device: str,
    seed: int | None = None,
) -> BasePolicyVecEnvWrapper:
    if is_libero(cfg):
        from resfit.libero.environments.libero import create_vectorized_env

        # Train on randomly sampled scenes and evaluate on the benchmark's fixed initial states.
        vec_env = create_vectorized_env(
            cfg.task,
            num_envs,
            seed=LIBERO_EVAL_SEED if evaluation else seed,
            num_eval_episodes=cfg.eval_num_episodes if evaluation else None,
            device=device,
            debug=cfg.debug,
            video_key=cfg.video_key,
        )
    else:
        from resfit.dexmg.environments.dexmg import create_vectorized_env

        vec_env = create_vectorized_env(
            env_name=cfg.task,
            num_envs=num_envs,
            device=device,
            video_key=cfg.video_key,
            debug=cfg.debug,
        )
    return BasePolicyVecEnvWrapper(
        vec_env=vec_env,
        base_policy=base_policy,
        action_scaler=action_scaler,
        state_standardizer=state_standardizer,
    )
