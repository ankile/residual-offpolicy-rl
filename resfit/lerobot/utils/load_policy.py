# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.  

# SPDX-License-Identifier: CC-BY-NC-4.0

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import torch
import wandb
from safetensors.torch import load_model

from resfit.lerobot.policies.act.modeling_act import ACTPolicy
from resfit.lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

logger = logging.getLogger(__name__)


def wandb_artifact_exists(name: str) -> bool:
    """Like `wandb.Api().artifact_exists`, which also returns False when the lookup itself fails."""
    try:
        wandb.Api().artifact(name)
    except wandb.errors.CommError as e:
        # The message is the only thing that tells a missing artifact or project from other failed lookups
        if not re.match(r"(artifact|artifact membership|project) '.*' not found (in|under)( entity)? '", str(e.exc)):
            raise
        return False
    return True


def find_wandb_checkpoint(project_path: str, run_id: str) -> str | None:
    """Return the artifact to resume a run from: its latest checkpoint, or its best one if no latest exists yet."""
    for name in (f"{project_path}/run_{run_id}_latest:latest", f"{project_path}/run_{run_id}_best:latest"):
        if wandb_artifact_exists(name):
            return name
    return None


def download_policy_from_wandb(
    run_id: str,
    *,
    step: str | None = None,
    artifact_version: str = "latest",
) -> tuple[Path, str]:
    """Download a policy checkpoint logged on W&B and return its folder.

    The policy is expected to have been created with the training utilities in
    `train_hf.py` and therefore to contain a `config.json` in the root of the
    downloaded artifact.
    """
    api = wandb.Api()
    project, id_ = run_id.split("/")

    if step is None or str(step).lower() == "latest":
        artifact_name = f"run_{id_}_latest:{artifact_version}"
        checkpoint_step = "latest"
    elif str(step).lower() == "best":
        artifact_name = f"run_{id_}_best:{artifact_version}"
        checkpoint_step = "best"
    else:
        artifact_name = f"run_{id_}_model_step_{step}:{artifact_version}"
        checkpoint_step = str(step)

    artifact_path = f"{project}/{artifact_name}"
    artifact = api.artifact(artifact_path)

    art_dir = Path(artifact.download())
    policy_dir = art_dir / "policy"  # The artifact root already contains the policy files.

    if not (policy_dir / "config.json").exists():
        raise FileNotFoundError(f"Policy directory not found inside downloaded artifact: {policy_dir}")

    return policy_dir, checkpoint_step


def resolve_policy_path(
    pretrained_path: str,
    wt_type: str = "best",
    wt_version: str = "latest",
) -> Path:
    """Resolve a pretrained_path to a local directory containing config.json + model.safetensors.

    Supports:
    - Local directory (if path exists on disk)
    - HuggingFace Hub repo ID (e.g. "ankile/resfit-act-square")
    - W&B artifact reference (e.g. "robomimic-square-bc/dzbkdpwp")
    """
    # 1. Local directory
    p = Path(pretrained_path)
    if p.is_dir():
        if not (p / "config.json").exists():
            raise FileNotFoundError(f"Local directory '{p}' exists but has no config.json")
        logger.info(f"Loading policy from local directory: {p}")
        return p

    # 2. HuggingFace Hub repo
    from huggingface_hub import hf_hub_download, repo_exists

    if repo_exists(pretrained_path, repo_type="model"):
        logger.info(f"Downloading policy from HuggingFace Hub: {pretrained_path}")
        config_path = hf_hub_download(pretrained_path, "config.json")
        hf_hub_download(pretrained_path, "model.safetensors")
        return Path(config_path).parent

    # 3. W&B artifact reference
    logger.info(f"Downloading policy from W&B: {pretrained_path}")
    policy_dir, _ = download_policy_from_wandb(
        pretrained_path, step=wt_type, artifact_version=wt_version
    )
    return policy_dir


def load_policy(policy_dir: Path) -> ACTPolicy:
    """Infer policy type (diffusion / act) from `config.json` and load weights."""

    with (policy_dir / "config.json").open() as f:
        cfg_dict = json.load(f)

    policy_name_field = str(cfg_dict.get("type", "")).lower()

    # TODO: improve policy-type inference logic when additional policies are added
    if "diffusion" in policy_name_field:
        raise NotImplementedError("Diffusion policy not implemented")
        return DiffusionPolicy.from_pretrained(policy_dir)
    if "use_vae" in cfg_dict:
        return ACTPolicy.from_pretrained(policy_dir)

    raise ValueError(f"Unknown policy type: {policy_name_field}")


def save_checkpoint(ckpt_dir: Path, step: int, policy, optimizer, success_rate: float | None = None) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Save model weights + config
    policy.save_pretrained(ckpt_dir / "policy")
    # Save optimizer & misc state
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "success_rate": success_rate,
        },
        ckpt_dir / "trainer_state.pt",
    )


def load_checkpoint(ckpt_dir: Path, policy, optimizer):
    """Load a checkpoint into *policy* and *optimizer* in place and return its number of completed updates."""
    state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu")
    # Keep the policy object: the optimizer updates its parameters, not those of a newly built policy
    load_model(policy, ckpt_dir / "policy" / "model.safetensors")
    optimizer.load_state_dict(state["optimizer"])
    # Not state["step"]: older "latest" checkpoints stored one less than the number of updates
    return max(int(s["step"]) for s in optimizer.state.values())
