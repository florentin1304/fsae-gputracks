"""Batched reward composition, weighting, and TensorBoard metrics (PyTorch)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# Column order matches ``torch.cat`` in :meth:`env.RacingEnv.reward_terms`.
REWARD_TERM_NAMES: tuple[str, ...] = (
    "progress",
    "velocity",
    "boundary",
    "action_divergence",
    "action_magnitude",
    "cone_collision",
    "finish",
)
NUM_REWARD_TERMS = len(REWARD_TERM_NAMES)

RAW_PREFIX = "Rewards Stepwise (Raw) / "
WEIGHTED_STEP_PREFIX = "Rewards Stepwise (Weighted) / "
EPISODIC_PREFIX = "Rewards Episodic  / "


class RewardManager(nn.Module):
    """Apply per-term weights, sum the RL reward, and track logging metrics."""

    def __init__(self, weights: torch.Tensor, *, num_envs: int) -> None:
        super().__init__()
        if weights.numel() != NUM_REWARD_TERMS:
            raise ValueError(
                f"Expected {NUM_REWARD_TERMS} weights ({REWARD_TERM_NAMES}), "
                f"got shape {tuple(weights.shape)}"
            )
        self.register_buffer(
            "weights",
            weights.reshape(1, NUM_REWARD_TERMS).to(dtype=torch.float32),
        )
        device = self.weights.device
        self._episodic_acc = torch.zeros(
            num_envs, NUM_REWARD_TERMS, dtype=torch.float32, device=device
        )
        self._pending_episodic: list[tuple[str, float]] = []

    @classmethod
    def from_sequence(
        cls,
        weights: Sequence[float],
        *,
        num_envs: int,
        device: torch.device,
    ) -> RewardManager:
        w = torch.tensor(list(weights), dtype=torch.float32, device=device)
        return cls(w, num_envs=num_envs)

    def reset(self, done: torch.Tensor | None = None) -> None:
        """No args: clear all state (env reset). With ``done``: finalize episodic sums for ended worlds."""
        if done is None:
            self._episodic_acc.zero_()
            self._pending_episodic.clear()
            return

        finished = done.to(dtype=torch.bool).view(-1)
        if not finished.any():
            return

        for row in self._episodic_acc[finished]:
            for idx, name in enumerate(REWARD_TERM_NAMES):
                self._pending_episodic.append(
                    (f"{EPISODIC_PREFIX}{name}", row[idx].item())
                )
        self._episodic_acc[finished] = 0.0

    def forward(self, terms: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Weighted total reward ``[W, 1]`` and stepwise scalars for ``infos["episode"]``."""
        self._check_terms(terms)
        terms = terms.to(dtype=torch.float32, device=self.weights.device)
        weighted = terms * self.weights
        self._episodic_acc.add_(weighted)
        rewards = weighted.sum(dim=-1, keepdim=True)

        raw_mean = terms.mean(dim=0)
        weighted_mean = weighted.mean(dim=0)
        stepwise_info = {
            f"{RAW_PREFIX}{name}": raw_mean[idx].detach()
            for idx, name in enumerate(REWARD_TERM_NAMES)
        }
        stepwise_info.update(
            {
                f"{WEIGHTED_STEP_PREFIX}{name}": weighted_mean[idx].detach()
                for idx, name in enumerate(REWARD_TERM_NAMES)
            }
        )
        return rewards, stepwise_info

    def flush(self) -> list[tuple[str, float]]:
        """Return and clear pending episodic metrics (trainer calls on demand)."""
        pending = self._pending_episodic
        self._pending_episodic = []
        return pending

    def _check_terms(self, terms: torch.Tensor) -> None:
        if terms.shape[-1] != NUM_REWARD_TERMS:
            raise ValueError(
                f"Expected terms [..., {NUM_REWARD_TERMS}], got {tuple(terms.shape)}"
            )
        if terms.shape[0] != self._episodic_acc.shape[0]:
            raise ValueError(
                f"Expected terms [{self._episodic_acc.shape[0]}, {NUM_REWARD_TERMS}], "
                f"got {tuple(terms.shape)}"
            )
