"""Batched reward composition: simulator terms × configurable weights (PyTorch)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# Column order matches ``torch.cat`` in :meth:`env.RacingEnv.reward_terms`.
REWARD_TERM_NAMES: tuple[str, ...] = (
    "progress",
    "boundary",
    "action_divergence",
    "cone_collision",
)
NUM_REWARD_TERMS = len(REWARD_TERM_NAMES)


class WeightedReward(nn.Module):
    """``reward = (terms * weights).sum(dim=-1, keepdim=True)`` on the sim device."""

    def __init__(self, weights: torch.Tensor) -> None:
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

    @classmethod
    def from_sequence(
        cls,
        weights: Sequence[float],
        *,
        device: torch.device,
    ) -> WeightedReward:
        w = torch.tensor(list(weights), dtype=torch.float32, device=device)
        return cls(w)

    def forward(self, terms: torch.Tensor) -> torch.Tensor:
        """``terms``: ``[num_worlds, NUM_REWARD_TERMS]`` → ``[num_worlds, 1]``."""
        if terms.shape[-1] != NUM_REWARD_TERMS:
            raise ValueError(
                f"Expected terms [..., {NUM_REWARD_TERMS}], got {tuple(terms.shape)}"
            )
        return (terms * self.weights).sum(dim=-1, keepdim=True)
