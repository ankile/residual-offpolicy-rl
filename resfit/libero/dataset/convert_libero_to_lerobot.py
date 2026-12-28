"""Convert the LIBERO demonstrations of one task to a LeRobotDataset for the offline replay buffer.

    uv run python -m resfit.libero.dataset.convert_libero_to_lerobot --task libero_90/37

The released files store 128x128 images recorded one step late. Images are therefore rendered again from the saved
simulator states, through the same `process_obs` as online rollouts. Demonstrations also continue for some steps after
the task is solved; they are cut at the first success, where online episodes end.
"""

from __future__ import annotations

import argparse
import os
import re

import h5py
import numpy as np
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME
from libero.libero import get_assets_path
from libero.libero.utils.utils import postprocess_model_xml
from tqdm import tqdm

from resfit.libero.environments.libero import (
    FPS,
    get_task,
    make_offscreen_env,
    process_obs,
    visible_gpu_ids,
)

DEMO_REPO = "yifengzhu-hf/LIBERO-datasets"


def dataset_repo_id(task_name: str) -> str:
    return f"local/{task_name}"


def load_demo_scene(env, model_xml: str) -> None:
    """Load a demo's own model, whose fixture poses are not part of the simulator state."""
    model_xml = re.sub(r'file="[^"]*/chiliocosm/assets/', f'file="{get_assets_path()}/', model_xml)
    # LIBERO renamed this object after recording the demos (same mesh and collision shapes).
    model_xml = model_xml.replace('"salad_dressing_1', '"new_salad_dressing_1')
    env.reset()
    env.reset_from_xml_string(postprocess_model_xml(model_xml))
    env.sim.reset()


def convert(task_name: str, num_episodes: int, camera_size: int) -> None:
    task = get_task(task_name)
    demo_path = hf_hub_download(DEMO_REPO, f"{task.problem_folder}/{task.name}_demo.hdf5", repo_type="dataset")
    env = make_offscreen_env(task, (visible_gpu_ids() or [0])[0])

    # Write under a temporary name, so that an interrupted conversion is never mistaken for a finished one.
    root = HF_LEROBOT_HOME / dataset_repo_id(task_name)
    assert not root.exists(), f"{root} already exists"
    partial_root = root.with_name(f"{root.name}.partial{os.getpid()}")

    dataset = None
    with h5py.File(demo_path) as f:
        demos = f["data"]
        for i in tqdm(range(min(num_episodes, len(demos))), desc=task_name):
            demo = demos[f"demo_{i}"]
            load_demo_scene(env, demo.attrs["model_file"])
            actions, states = demo["actions"][()], demo["states"][()]
            for t, (action, state) in enumerate(zip(actions, states, strict=True)):
                obs = process_obs(env.set_init_state(state), camera_size)
                done = env.check_success() or t == len(states) - 1
                frame = {
                    key: (v.transpose(1, 2, 0) * 255.0).round().astype(np.uint8) if "observation.images" in key else v
                    for key, v in obs.items()
                }
                frame |= {"action": action.astype(np.float32), "next.done": np.array([bool(done)])}
                is_image = {key: value.ndim == 3 for key, value in frame.items()}
                if dataset is None:
                    dataset = LeRobotDataset.create(
                        dataset_repo_id(task_name),
                        fps=FPS,
                        root=partial_root,
                        use_videos=False,
                        features={
                            key: {
                                "dtype": "image" if is_image[key] else str(v.dtype),
                                "shape": v.shape,
                                "names": ["height", "width", "channels"] if is_image[key] else None,
                            }
                            for key, v in frame.items()
                        },
                    )
                dataset.add_frame({**frame, "task": task.language})
                if done:
                    break
            dataset.save_episode()
    dataset.finalize()
    env.close()
    partial_root.rename(root)
    print(f"Wrote {dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--camera-size", type=int, default=84)
    args = parser.parse_args()
    convert(args.task, args.num_episodes, args.camera_size)
