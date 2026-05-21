"""Unit tests for :class:`rl.done.DoneManager`."""

from __future__ import annotations

import torch

from rl.done import DONES_PREFIX, DoneManager


def test_forward_tracks_and_flush_percentages() -> None:
    manager = DoneManager.from_bools(
        (True, True, True), device=torch.device("cpu")
    )

    terms = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
    )
    terminated = torch.tensor([[0.0], [1.0]])
    truncated = torch.tensor([[1.0], [0.0]])

    term, trunc = manager(terms)
    assert term[1].item() and trunc[0].item()
    assert manager._period_total == 2

    logs = dict(manager.flush())
    assert logs[f"{DONES_PREFIX}step_limit"] == 50.0
    assert logs[f"{DONES_PREFIX}laps_complete"] == 50.0
    assert manager._period_total == 0


def test_priority_step_limit_over_laps() -> None:
    manager = DoneManager.from_bools(
        (True, True, False), device=torch.device("cpu")
    )
    terms = torch.tensor([[1.0, 1.0, 0.0]])
    manager(terms)
    assert manager._period_counts["step_limit"] == 1
    assert manager._period_counts["laps_complete"] == 0
