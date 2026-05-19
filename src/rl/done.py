"""Batched done composition: simulator terms masked in Python (PyTorch)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# Column order matches :meth:`env.RacingEnv.done_terms`.
DONE_TERM_NAMES: tuple[str, ...] = (
    "step_limit",
    "laps_complete",
    "out_of_bounds",
)
NUM_DONE_TERMS = len(DONE_TERM_NAMES)
IDX_STEP_LIMIT = 0
IDX_LAPS_COMPLETE = 1
IDX_OUT_OF_BOUNDS = 2


class MaskedDone(nn.Module):
    """Maps per-term done measurements to Gymnasium ``terminated`` / ``truncated``."""

    def __init__(self, enabled: torch.Tensor) -> None:
        super().__init__()
        if enabled.numel() != NUM_DONE_TERMS:
            raise ValueError(
                f"Expected {NUM_DONE_TERMS} flags ({DONE_TERM_NAMES}), "
                f"got shape {tuple(enabled.shape)}"
            )
        mask = enabled.reshape(NUM_DONE_TERMS).to(dtype=torch.float32)
        self.register_buffer("mask", mask)
        term_mask = mask.reshape(1, NUM_DONE_TERMS)
        terminated_mask = term_mask.clone()
        terminated_mask[:, IDX_STEP_LIMIT] = 0.0
        self.register_buffer("terminated_mask", terminated_mask)
        self.register_buffer(
            "truncated_mask",
            term_mask[:, IDX_STEP_LIMIT : IDX_STEP_LIMIT + 1].clone(),
        )

    @classmethod
    def from_bools(
        cls,
        enabled: Sequence[bool],
        *,
        device: torch.device,
    ) -> MaskedDone:
        flags = torch.tensor(
            [float(v) for v in enabled], dtype=torch.float32, device=device
        )
        return cls(flags)

    def forward(
        self, terms: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``terms``: ``[num_worlds, NUM_DONE_TERMS]`` → ``terminated``, ``truncated`` ``[W, 1]`` bool."""
        if terms.shape[-1] != NUM_DONE_TERMS:
            raise ValueError(
                f"Expected terms [..., {NUM_DONE_TERMS}], got {tuple(terms.shape)}"
            )
        t = terms.to(dtype=torch.float32)
        terminated = (t * self.terminated_mask).amax(dim=-1, keepdim=True) > 0.5
        truncated = (t * self.truncated_mask).amax(dim=-1, keepdim=True) > 0.5
        return terminated, truncated

    def should_reset(self, terms: torch.Tensor) -> torch.Tensor:
        """OR of all enabled terms — worlds that need ``reset_tensor=1``."""
        active = terms.to(dtype=torch.float32) * self.mask.reshape(1, NUM_DONE_TERMS)
        return (active.amax(dim=-1, keepdim=True) > 0.5)
