"""Serve an openpi checkpoint over openpi's websocket protocol, with batched observations.

Runs in openpi's own environment, from the root of this repo:

    uv run --project third_party/openpi python -m resfit.openpi.serve_policy --port 8000

openpi's `Policy.infer` handles a single observation. `BatchedPolicy` applies the same transforms per
observation and the same `sample_actions` to the stacked batch, so that vectorized environments share one
forward pass. The websocket server and client are openpi's own, without the keepalive pings (see `PolicyClient`).
"""

import dataclasses
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tyro
import websockets.asyncio.server
from openpi.models import model as _model
from openpi.policies import libero_policy, policy_config
from openpi.policies.policy import Policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer, _health_check
from openpi.training import config as train_config
from openpi_client.base_policy import BasePolicy


class BatchedPolicy(BasePolicy):
    def __init__(self, policy: Policy):
        self._policy = policy

    def infer(self, obs: dict) -> dict:
        """Map observations with a leading batch dimension to {"actions": (B, horizon, action_dim)}."""
        batch_size = len(obs["prompt"])
        samples = [self._policy._input_transform({k: v[i] for k, v in obs.items()}) for i in range(batch_size)]
        # Pad to 1, 2 or a multiple of 4, so that only a few batch sizes are ever compiled.
        padded_size = batch_size if batch_size <= 2 else -(-batch_size // 4) * 4
        samples += samples[:1] * (padded_size - batch_size)
        inputs = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *samples)

        self._policy._rng, rng = jax.random.split(self._policy._rng)
        actions = self._policy._sample_actions(
            rng, _model.Observation.from_dict(inputs), **self._policy._sample_kwargs
        )
        states, actions = np.asarray(inputs["state"]), np.asarray(actions)
        outputs = [
            self._policy._output_transform({"state": states[i], "actions": actions[i]})["actions"]
            for i in range(batch_size)
        ]
        return {"actions": np.stack(outputs)}


class PolicyServer(WebsocketPolicyServer):
    async def run(self) -> None:
        options = {"compression": None, "max_size": None, "ping_interval": None, "process_request": _health_check}
        async with websockets.asyncio.server.serve(self._handler, self._host, self._port, **options) as server:
            await server.serve_forever()


@dataclasses.dataclass
class Args:
    config: str = "pi05_libero"
    checkpoint: str = "gs://openpi-assets/checkpoints/pi05_libero"
    port: int = 8000
    seed: int = 0
    # Batch sizes to compile before accepting connections.
    warmup_batch_sizes: tuple[int, ...] = (1,)


def main(args: Args) -> None:
    assert jax.default_backend() == "gpu", f"JAX sees no GPU: {jax.devices()}"
    policy = policy_config.create_trained_policy(train_config.get_config(args.config), args.checkpoint)
    policy._rng = jax.random.key(args.seed)
    batched = BatchedPolicy(policy)
    for batch_size in args.warmup_batch_sizes:
        example = [libero_policy.make_libero_example() for _ in range(batch_size)]
        batched.infer({k: np.stack([e[k] for e in example]) for k in example[0]})
        logging.info("Compiled batch size %d", batch_size)
    metadata = {"policy": Path(args.checkpoint).name}
    logging.info("Serving %s on port %d", args.checkpoint, args.port)
    PolicyServer(batched, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
