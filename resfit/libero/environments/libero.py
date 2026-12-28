"""LIBERO tasks behind the same vectorized interface as the DexMimicGen tasks.

A task is named "<suite>/<task index>", e.g. "libero_90/37". Observation and rollout conventions follow openpi's
examples/libero/main.py, so that the released openpi LIBERO checkpoints see the inputs they were trained on.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

# LIBERO writes its install paths to a config file, by default in the home directory. Keep one per environment, so
# that installs on different machines or in different venvs cannot pick up each other's paths.
os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path(sys.prefix) / "libero_config"))

from libero.libero.benchmark import Task, get_benchmark  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi_client import image_tools  # noqa: E402

from resfit.rl_finetuning.wrappers.vec_env import (  # noqa: E402
    VectorizedEnvWrapper,
    make_vector_env,
    visible_gpu_ids,
)

CAMERAS = ("agentview", "robot0_eye_in_hand")
# Images for the base policy (uint8, HWC, 224x224), in the order (third-person, wrist). The RL networks use the
# "observation.images.*" keys (float32, CHW, `camera_size`) instead.
POLICY_IMAGE_KEYS = tuple(f"observation.policy_images.{camera}" for camera in CAMERAS)

RENDER_SIZE = 256
POLICY_IMAGE_SIZE = 224
FPS = 20
NUM_WAIT_STEPS = 10  # let the objects settle after a reset
NOOP_ACTION = np.array([0.0] * 6 + [-1.0])
MAX_EPISODE_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def get_task(task_name: str) -> Task:
    suite, index = task_name.split("/")
    return get_benchmark(suite)().get_task(int(index))


def get_init_states(task_name: str) -> np.ndarray:
    """The benchmark's fixed initial simulator states, (50, state_dim)."""
    suite, index = task_name.split("/")
    return get_benchmark(suite)().get_task_init_states(int(index))


def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    w = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(w) / den


def process_obs(raw_obs: dict, camera_size: int) -> dict[str, np.ndarray]:
    state = (raw_obs["robot0_eef_pos"], quat_to_axis_angle(raw_obs["robot0_eef_quat"]), raw_obs["robot0_gripper_qpos"])
    obs = {"observation.state": np.concatenate(state).astype(np.float32)}
    for camera, policy_key in zip(CAMERAS, POLICY_IMAGE_KEYS, strict=True):
        # robosuite renders upside down; openpi rotates by 180 degrees (rather than flipping).
        image = np.ascontiguousarray(raw_obs[f"{camera}_image"][::-1, ::-1])
        obs[policy_key] = image_tools.resize_with_pad(image, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE)
        small = cv2.resize(image, (camera_size, camera_size), interpolation=cv2.INTER_AREA)
        obs[f"observation.images.{camera}"] = small.astype(np.float32).transpose(2, 0, 1) / 255.0
    return obs


def make_offscreen_env(task: Task, render_gpu_device_id: int) -> OffScreenRenderEnv:
    bddl_dir = Path(sys.modules["libero.libero"].__file__).parent / "bddl_files"
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_dir / task.problem_folder / task.bddl_file),
        camera_names=list(CAMERAS),
        camera_heights=RENDER_SIZE,
        camera_widths=RENDER_SIZE,
        render_gpu_device_id=render_gpu_device_id,
    )


class LiberoEnv(gym.Env):
    """One LIBERO task with a sparse reward of 1 on success, which also ends the episode.

    With `init_state_ids`, successive resets cycle through those benchmark initial states, and
    `reset(options={"restart_init_states": True})` starts the cycle over. Without, every reset samples a new scene
    from the task's initial state distribution.
    """

    def __init__(
        self,
        task_name: str,
        *,
        seed: int,
        init_state_ids: Sequence[int] | None = None,
        camera_size: int = 84,
        render_gpu_device_id: int = 0,
    ):
        self.camera_size = camera_size
        self.max_episode_steps = MAX_EPISODE_STEPS[task_name.split("/")[0]]
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": FPS, "horizon": self.max_episode_steps}
        self.render_mode = "rgb_array"

        self.init_states = None
        if init_state_ids is not None:
            all_states = get_init_states(task_name)
            self.init_states = [all_states[i % len(all_states)] for i in init_state_ids]
        self._next_init_state = 0
        self._episode_steps = 0

        self.env = make_offscreen_env(get_task(task_name), render_gpu_device_id)
        # LIBERO samples from numpy's global generator, including fixture poses that the init states do not cover.
        self.env.seed(seed)
        np.random.seed(seed)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        spaces = {
            "observation.state": gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32),
        }
        for camera, policy_key in zip(CAMERAS, POLICY_IMAGE_KEYS, strict=True):
            spaces[policy_key] = gym.spaces.Box(0, 255, (POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3), np.uint8)
            spaces[f"observation.images.{camera}"] = gym.spaces.Box(0, 1, (3, camera_size, camera_size), np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def _process_obs(self, raw_obs: dict) -> dict[str, np.ndarray]:
        self._frame = raw_obs["agentview_image"][::-1, ::-1]
        return process_obs(raw_obs, self.camera_size)

    def reset(self, *, seed=None, options=None):
        if options is not None and options.get("restart_init_states", False):
            self._next_init_state = 0
        self.env.reset()
        if self.init_states is not None:
            self.env.set_init_state(self.init_states[self._next_init_state % len(self.init_states)])
            self._next_init_state += 1
        for _ in range(NUM_WAIT_STEPS):
            raw_obs, _, _, _ = self.env.step(NOOP_ACTION)
        self._episode_steps = 0
        return self._process_obs(raw_obs), {}

    def step(self, action):
        raw_obs, _, success, _ = self.env.step(np.asarray(action, dtype=np.float64))
        self._episode_steps += 1
        success = bool(success)
        truncated = not success and self._episode_steps >= self.max_episode_steps
        info = {}
        if success or truncated:
            info = {"success": success, "episode_steps": self._episode_steps}
        return self._process_obs(raw_obs), float(success), success, truncated, info

    def render(self) -> np.ndarray:
        """The latest third-person camera image (H, W, 3), uint8."""
        return np.ascontiguousarray(self._frame)

    def close(self):
        self.env.close()


def _env_fn(task_name: str, kwargs: dict) -> Callable[[], LiberoEnv]:
    return lambda: LiberoEnv(task_name, **kwargs)


def create_vectorized_env(
    task_name: str,
    num_envs: int,
    *,
    seed: int,
    device: str = "cpu",
    num_eval_episodes: int | None = None,
    camera_size: int = 84,
    debug: bool = False,
    video_key: str = "observation.images.agentview",
) -> VectorizedEnvWrapper:
    """Create `num_envs` copies of a task.

    With `num_eval_episodes`, that many episodes are dealt out round-robin, so that episode j of environment i starts
    from benchmark initial state i + j * num_envs (modulo the 50 there are). Without, scenes are sampled at random.
    """
    gpu_ids = visible_gpu_ids() or [0]
    env_fns = [
        _env_fn(
            task_name,
            {
                "seed": seed + i,
                "init_state_ids": None if num_eval_episodes is None else range(i, num_eval_episodes, num_envs),
                "camera_size": camera_size,
                "render_gpu_device_id": gpu_ids[i % len(gpu_ids)],
            },
        )
        for i in range(num_envs)
    ]
    return VectorizedEnvWrapper(make_vector_env(env_fns, debug=debug), video_key, device)
