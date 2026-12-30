"""Finetune openpi's public `pi0_libero` on the converted demos of a few LIBERO tasks, with openpi's own training loop.

Runs in openpi's environment, on one or more GPUs with 80 GB (see `resfit.openpi.match_starting_policies`):

    python -m resfit.openpi.finetune_libero --checkpoint <pi0_libero> --demos $HF_LEROBOT_HOME/local \
        --tasks libero_90/1 libero_90/2 --work-dir <local disk>

Writes <work-dir>/checkpoints/<step>/{params,assets}, which `resfit.openpi.serve_policy --config pi0_libero` can serve.
"""

import argparse
import dataclasses
import functools
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import openpi.shared.array_typing as at
import openpi.training.checkpoints as checkpoints
import openpi.training.config as train_config
import openpi.training.data_loader as data_loader
import openpi.training.optimizer as optimizer
import openpi.training.weight_loaders as weight_loaders
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

IMAGES = {
    "image": "observation.policy_images.agentview",
    "wrist_image": "observation.policy_images.robot0_eye_in_hand",
}


def unpack_demos(demos: Path, tasks: list[str], out: Path) -> None:
    """Write all demo frames as plain arrays, because decoding images while training is too slow.

    Frames where the arm and gripper are commanded to stay still are dropped, as in openpi's LIBERO data.
    """
    tables, prompts, last, offset = [], [], [], 0
    for task in tasks:
        table = pq.ParquetDataset(sorted((demos / task / "data").glob("*/*.parquet"))).read()
        action, episode = np.array(table["action"].to_pylist()), table["episode_index"].to_numpy()
        same_gripper = np.r_[False, (action[1:, -1] == action[:-1, -1]) & (episode[1:] == episode[:-1])]
        keep = ~((np.linalg.norm(action[:, :-1], axis=1) < 1e-4) & same_gripper)
        table, episode = table.filter(keep), episode[keep]
        # Index of the last frame of each frame's episode; action chunks stop there.
        last.append(offset + np.searchsorted(episode, episode, side="right") - 1)
        prompts += [pd.read_parquet(demos / task / "meta" / "tasks.parquet").index[0]] * len(table)
        offset += len(table)
        tables.append(table)

    out.mkdir(parents=True)
    np.save(out / "last.npy", np.concatenate(last))
    np.save(out / "prompt.npy", np.array(prompts))
    for name, key in {"state": "observation.state", "actions": "action"}.items():
        np.save(out / f"{name}.npy", np.concatenate([np.array(t[key].to_pylist(), np.float32) for t in tables]))
    for name, key in IMAGES.items():
        encoded = [image["bytes"] for t in tables for image in t[key].to_pylist()]
        images = np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.uint8, (offset, 224, 224, 3))

        def decode(i, images=images, encoded=encoded):
            images[i] = np.asarray(Image.open(io.BytesIO(encoded[i])))

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(decode, range(offset), chunksize=256))
        images.flush()


@functools.cache
def open_arrays(directory: Path) -> dict[str, np.ndarray]:
    return {path.stem: np.load(path, mmap_mode="r") for path in directory.glob("*.npy")}


@dataclasses.dataclass
class DemoDataset:
    """Unpacked demos with the keys of openpi's LIBERO dataset. Every data loader process opens the arrays itself."""

    directory: Path
    action_horizon: int

    def __len__(self) -> int:
        return len(open_arrays(self.directory)["last"])

    def __getitem__(self, index) -> dict:
        arrays = open_arrays(self.directory)
        chunk = np.minimum(np.arange(index, index + self.action_horizon), arrays["last"][index])
        frame = {key: np.array(arrays[key][index]) for key in ("image", "wrist_image", "state")}
        return frame | {"actions": np.array(arrays["actions"][chunk]), "prompt": str(arrays["prompt"][index])}


def save_for_inference(manager, state, loader, step: int) -> None:
    """openpi's `save_state` without the optimizer state, and in the half precision the policy is served in."""
    data_config = loader.data_config()

    def save_assets(directory) -> None:
        checkpoints._normalize.save(directory / data_config.asset_id, data_config.norm_stats)

    with at.disable_typechecking():
        _, params = checkpoints._split_params(state)
        params = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
    manager.save(step, {"assets": save_assets, "params": {"params": params}})


def make_config(args: argparse.Namespace) -> train_config.TrainConfig:
    base = train_config.get_config("pi0_libero")
    assets = train_config.AssetsConfig(str(args.checkpoint / "assets"), "physical-intelligence/libero")
    return dataclasses.replace(
        base,
        data=dataclasses.replace(base.data, repo_id="local/demos", assets=assets),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(args.checkpoint / "params")),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=args.steps, decay_lr=2.5e-6
        ),
        num_train_steps=args.steps + 1,  # the last step is saved too
        save_interval=args.save_interval,
        keep_period=args.save_interval,
        num_workers=8,
        overwrite=True,
        wandb_enabled=False,
        exp_name="finetune",
        checkpoint_base_dir=str(args.work_dir / "openpi"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--save-interval", type=int, default=500)
    args = parser.parse_args()
    from scripts import train  # openpi's, from third_party/openpi

    arrays = args.work_dir / "arrays"
    unpack_demos(args.demos, args.tasks, arrays)
    config = make_config(args)
    data_loader.create_torch_dataset = lambda data_config, horizon, model_config: DemoDataset(arrays, horizon)
    checkpoints.save_state = save_for_inference
    train.main(config)
    config.checkpoint_dir.rename(args.work_dir / "checkpoints")


if __name__ == "__main__":
    main()
