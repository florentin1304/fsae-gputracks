"""Batched done composition, Gymnasium signals, and termination metrics (PyTorch)."""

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

DONES_PREFIX = "Dones / "
# Exclusive attribution when multiple terms fire on the same step.
_DONE_CAUSE_PRIORITY: tuple[int, ...] = (
    IDX_STEP_LIMIT,
    IDX_LAPS_COMPLETE,
    IDX_OUT_OF_BOUNDS,
)


class DoneManager(nn.Module):
    """Map simulator done terms to Gymnasium flags and log termination mix per collection period."""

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
        self._enabled_names = tuple(
            name for name, flag in zip(DONE_TERM_NAMES, enabled.tolist()) if flag
        )
        self._period_counts = {name: 0 for name in DONE_TERM_NAMES}
        self._period_total = 0

    @classmethod
    def from_bools(
        cls,
        enabled: Sequence[bool],
        *,
        device: torch.device,
    ) -> DoneManager:
        flags = torch.tensor(
            [float(v) for v in enabled], dtype=torch.float32, device=device
        )
        return cls(flags)

    def reset(self) -> None:
        """Clear termination counters (env reset)."""
        for name in DONE_TERM_NAMES:
            self._period_counts[name] = 0
        self._period_total = 0

    def forward(
        self, terms: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``terms`` → ``terminated``, ``truncated`` ``[W, 1]``; count episode-end causes."""
        self._check_terms(terms)
        t = terms.to(dtype=torch.float32, device=self.mask.device)
        terminated = (t * self.terminated_mask).amax(dim=-1, keepdim=True) > 0.5
        truncated = (t * self.truncated_mask).amax(dim=-1, keepdim=True) > 0.5

        finished = (terminated | truncated).view(-1)
        if finished.any():
            active = (t > 0.5) & (self.mask > 0.5)
            for env_idx in finished.nonzero(as_tuple=False).view(-1):
                row = active[env_idx]
                cause: str | None = None
                for idx in _DONE_CAUSE_PRIORITY:
                    if row[idx].item():
                        cause = DONE_TERM_NAMES[idx]
                        break
                if cause is None:
                    continue
                self._period_counts[cause] += 1
                self._period_total += 1

        return terminated, truncated

    def should_reset(self, terms: torch.Tensor) -> torch.Tensor:
        """OR of all enabled terms — worlds that need ``reset_tensor=1``."""
        self._check_terms(terms)
        active = terms.to(dtype=torch.float32, device=self.mask.device) * self.mask.reshape(
            1, NUM_DONE_TERMS
        )
        return (active.amax(dim=-1, keepdim=True) > 0.5)

    def flush(self) -> list[tuple[str, float]]:
        """Termination mix (percent) for the collection period since the last flush."""
        if self._period_total == 0:
            return []

        total = float(self._period_total)
        logs = [
            (f"{DONES_PREFIX}{name}", 100.0 * self._period_counts[name] / total)
            for name in self._enabled_names
        ]
        self.reset()
        return logs

    def _check_terms(self, terms: torch.Tensor) -> None:
        if terms.shape[-1] != NUM_DONE_TERMS:
            raise ValueError(
                f"Expected terms [..., {NUM_DONE_TERMS}], got {tuple(terms.shape)}"
            )
