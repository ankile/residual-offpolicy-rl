# ResFiT

This repository contains the official release of code for paper "Residual Off-Policy RL for Finetuning Behavior Cloning Policies".

Website: https://residual-offpolicy-rl.github.io/

Paper: https://arxiv.org/abs/2509.19301

## Getting Started

### Environment Setup

#### 1. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### 2. Install dependencies and create virtual environment

```bash
uv sync
```

There is no need to activate the environment: `uv run` uses it automatically. Run all commands from the repo root. The launch scripts also work this way, e.g. `uv run bash resfit/lerobot/shell/launch_act_square.sh`.

**Note:** If your system has multiple CUDA toolkit versions, `torchcodec` may fail to find the right NPP libraries. Fix by setting:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
```

#### 3. Log into Hugging Face and wandb

Login to Hugging Face to access dataset and wandb for policy weights saving and loading:

```bash
uv run hf auth login
uv run wandb login
```

#### 4. Verify CUDA support

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Launch training

### BC policy training

First we need to train the base BC policy. Taking TwoArmCoffee as an example:

```
uv run python -m resfit.lerobot.scripts.train_bc_dexmg \
    --dataset ankile/dexmg-two-arm-coffee \
    --policy act \
    --steps 200000 \
    --batch_size 256 \
    --wandb_project dexmg-bc \
    --eval_env TwoArmCoffee \
    --rollout_freq 5000 \
    --eval_video_key observation.images.frontview \
    --eval_render_size 224 \
    --eval_num_envs 16 \
    --eval_num_episodes 100 \
    --wandb_enable
```

After training finished, set `pretrained_path` to the base policy (W&B `project_name/run_id`, Hugging Face Hub repo, or local directory) in the corresponding task config in [residual_td3.py](./resfit/rl_finetuning/config/residual_td3.py).

### Residual RL training

Next we can train our residual RL policy:

```
uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_coffee_config \
    algo.prefetch_batches=4 \
    algo.n_step=5 \
    algo.gamma=0.995 \
    algo.learning_starts=10_000 \
    algo.critic_warmup_steps=10_000 \
    algo.num_updates_per_iteration=4 \
    algo.stddev_max=0.025 \
    algo.stddev_min=0.025 \
    algo.buffer_size=300_000 \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=1e-6 \
    wandb.project=dexmg-coffee \
    wandb.name=resfit \
    wandb.group=resfit \
    debug=false
```

## Finetuning openpi's pi0.5 on LIBERO

The residual policy can also run on top of [openpi](https://github.com/Physical-Intelligence/openpi)'s released `pi05_libero` checkpoint. There are two processes, each with its own environment: an openpi policy server, and the simulator plus residual RL. LIBERO needs robosuite 1.4 and DexMimicGen needs 1.5, so LIBERO also replaces the default environment:

```bash
git submodule update --init third_party/openpi
uv sync --no-default-groups --group libero   # `uv sync` switches back to DexMimicGen

# In a second terminal: downloads the checkpoint (12 GB) on first use
XLA_PYTHON_CLIENT_PREALLOCATE=false GIT_LFS_SKIP_SMUDGE=1 \
    uv run --project third_party/openpi python -m resfit.openpi.serve_policy --port 8000
```

A task is named `<suite>/<task index>`, for example `libero_90/37`. Measure the base policy to choose tasks with room to improve, convert a task's demonstrations, then train:

```bash
python -m resfit.libero.scripts.evaluate_base_policy --suites libero_90 --output-dir outputs/libero_base
python -m resfit.libero.dataset.convert_libero_to_lerobot --task libero_90/37
python -m resfit.rl_finetuning.scripts.train_residual_td3 --config-name=residual_td3_libero_config task=libero_90/37
python -m resfit.libero.scripts.evaluate_residual --checkpoint <run dir>/models/latest.pt
```

`pi05_libero` was trained on the spatial, object, goal and 10 suites, not on `libero_90`. Training samples new scenes on every reset; evaluation uses the benchmark's 50 fixed initial states.

On SLURM, `slurm/with_openpi_server.sh` sets up both environments on the node, starts the server and runs any of these commands next to it. `slurm/expanse.sh` does the same on SDSC Expanse's H100s.
