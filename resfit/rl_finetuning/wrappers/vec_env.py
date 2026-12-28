# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.  

# SPDX-License-Identifier: CC-BY-NC-4.0

"""Vectorized environment helpers shared by the DexMimicGen and LIBERO suites (imports no simulator)."""

import os

import gymnasium as gym
import numpy as np
import torch


def visible_gpu_ids() -> list[int]:
    """Device ordinals from CUDA_VISIBLE_DEVICES, or all devices if it is not set."""
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if cuda_visible_devices is not None:
        return [int(x) for x in cuda_visible_devices.split(",") if x.strip() != ""]
    return list(range(torch.cuda.device_count()))


def make_vector_env(env_fns: list, debug: bool = False) -> gym.vector.VectorEnv:
    """Vectorize *env_fns* in subprocesses, or in this process when *debug* is set."""
    if debug:
        return gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    return gym.vector.AsyncVectorEnv(
        env_fns,
        shared_memory=True,  # Avoid shared memory issues with complex observations
        copy=True,  # Ensure observations are properly copied
        context="spawn",  # Use spawn for CUDA compatibility
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


class VectorizedEnvWrapper:
    """Simple wrapper around gymnasium vectorized environments to add rendering capability."""

    def __init__(
        self, vec_env: gym.vector.SyncVectorEnv | gym.vector.AsyncVectorEnv, video_key: str, device: str = "cpu"
    ):
        self.vec_env = vec_env
        self.video_key = video_key
        self._last_obs = None
        self.device = device

    def reset(self, **kwargs):
        obs, info = self.vec_env.reset(**kwargs)
        self._last_obs = obs
        obs = self._convert_obs_to_torch(obs, self.device)
        return obs, info

    def step(self, actions: torch.Tensor):
        obs, rewards, terminated, truncated, info = self.vec_env.step(actions.cpu().numpy())
        self._last_obs = obs

        # Convert to torch tensors
        obs = self._convert_obs_to_torch(obs, self.device)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        terminated = torch.tensor(terminated, device=self.device, dtype=torch.bool)
        truncated = torch.tensor(truncated, device=self.device, dtype=torch.bool)

        return obs, rewards, terminated, truncated, info

    def render(self) -> np.ndarray:
        """Return RGB frames from all environments (num_envs, H, W, 3, uint8) for video recording."""
        frames: np.ndarray | None = self.vec_env.render()
        if frames is None:
            raise RuntimeError("No frames returned from vectorized environment")
        return frames

    @property
    def fps(self):
        return self.vec_env.metadata["render_fps"]

    def close(self):
        return self.vec_env.close()

    def __getattr__(self, name):
        """Delegate unknown attributes to the underlying vectorized environment."""
        return getattr(self.vec_env, name)

    def _convert_obs_to_torch(self, obs, device):
        """Convert numpy observations from vectorized env to PyTorch tensors for policy."""
        if isinstance(obs, dict):
            torch_obs = {}
            for key, value in obs.items():
                if isinstance(value, np.ndarray):
                    torch_obs[key] = torch.from_numpy(value).to(device)
                else:
                    torch_obs[key] = value
            return torch_obs
        if isinstance(obs, np.ndarray):
            return torch.from_numpy(obs).to(device)
        return obs
