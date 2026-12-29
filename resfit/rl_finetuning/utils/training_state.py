# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# SPDX-License-Identifier: CC-BY-NC-4.0

"""Save and restore a residual RL run, so that a preempted job continues instead of starting over."""

from pathlib import Path

import torch
from torchrl.data import ReplayBuffer

from resfit.rl_finetuning.off_policy.rl.q_agent import QAgent
from resfit.rl_finetuning.utils.checkpoint import save_checkpoint


class TrainingState:
    """The agent, its optimizers, training counters and the online replay buffer, in one directory.

    The buffer is written in pieces: every save adds one file with the transitions collected since the previous one.
    state.pt is replaced last and lists the pieces that belong to it, so an interrupted save leaves the previous state
    intact.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.path = self.directory / "state.pt"
        self.data = torch.load(self.path, map_location="cpu", weights_only=False) if self.path.exists() else None
        # Each piece holds the transitions with these write counts: [start, end)
        self._pieces: list[tuple[int, int]] = self.data["buffer_pieces"] if self.data is not None else []

    def _piece_path(self, i: int) -> Path:
        return self.directory / f"online_buffer_{i:04d}.pt"

    def save(self, agent: QAgent, online_rb: ReplayBuffer, global_step: int, **counters) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        start, end = self._pieces[-1][1] if self._pieces else 0, online_rb.write_count
        assert end - start <= online_rb._storage.max_size, "transitions were overwritten before they could be saved"
        if end > start:
            piece = online_rb._storage.get(torch.arange(start, end) % online_rb._storage.max_size)
            torch.save(piece, self._piece_path(len(self._pieces)))
            self._pieces.append((start, end))
        partial = self.path.with_suffix(".partial")
        save_checkpoint(agent, partial, global_step, buffer_pieces=self._pieces, counters=counters)
        partial.rename(self.path)

    def load_buffer(self, online_rb: ReplayBuffer) -> None:
        """Refill an empty buffer. The pieces hold finished n-step transitions, so this skips the n-step transform."""
        assert online_rb.write_count == 0
        for i in range(len(self._pieces)):
            online_rb._extend(torch.load(self._piece_path(i), weights_only=False))
        assert online_rb.write_count == self._pieces[-1][1]

    def load_agent(self, agent: QAgent) -> None:
        agent.load_state_dict(self.data["agent_state_dict"])
        for kind in ("optimizer_state_dict", "scheduler_state_dict"):
            for name, state in self.data.get(kind, {}).items():
                getattr(agent, name).load_state_dict(state)
