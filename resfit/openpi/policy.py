"""openpi base policy, queried through the server in `resfit.openpi.serve_policy`."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from websockets.sync.client import connect

from resfit.libero.environments.libero import POLICY_IMAGE_KEYS


def _to_uint8_hwc(images: torch.Tensor) -> np.ndarray:
    """LeRobot datasets return images as float CHW in [0, 1]; the environments return uint8 HWC."""
    if images.is_floating_point():
        images = (images * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1)
    return images.cpu().numpy()


class PolicyClient(WebsocketClientPolicy):
    """openpi's client without keepalive pings: they end the connection when either side stalls for 20 seconds, which
    happens when a node is busy or a checkpoint is slow to write. A server that dies still closes the connection."""

    def _wait_for_server(self):
        connection = connect(self._uri, compression=None, max_size=None, ping_interval=None)
        return connection, msgpack_numpy.unpackb(connection.recv())


class OpenPIPolicy:
    """Action-chunking policy with one action queue per environment, like `ACTPolicy.select_action`."""

    def __init__(self, host: str, port: int, prompt: str, replan_steps: int):
        self.client = PolicyClient(host, port)
        self.prompt = prompt
        self.replan_steps = replan_steps
        self._queues: list[deque[np.ndarray]] = []

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._queues = []
            return
        for i in env_ids:
            self._queues[int(i)].clear()

    def select_action(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the next action for every environment, querying the server for those with an empty queue."""
        state = obs["observation.state"]
        if not self._queues:
            self._queues = [deque() for _ in range(len(state))]
        assert len(self._queues) == len(state)

        replan = [i for i, queue in enumerate(self._queues) if not queue]
        if replan:
            image, wrist_image = (_to_uint8_hwc(obs[key][replan]) for key in POLICY_IMAGE_KEYS)
            chunks = self.client.infer(
                {
                    "observation/image": image,
                    "observation/wrist_image": wrist_image,
                    "observation/state": state[replan].cpu().numpy(),
                    "prompt": [self.prompt] * len(replan),
                }
            )["actions"]
            assert chunks.shape[1] >= self.replan_steps
            for i, chunk in zip(replan, chunks, strict=True):
                self._queues[i].extend(chunk[: self.replan_steps])

        actions = np.stack([queue.popleft() for queue in self._queues])
        return torch.as_tensor(actions, dtype=torch.float32, device=state.device)
