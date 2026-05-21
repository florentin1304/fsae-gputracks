"""Unit tests for :class:`rl.reward.RewardManager`."""

from __future__ import annotations

import torch

from rl.reward import (
    EPISODIC_PREFIX,
    RAW_PREFIX,
    WEIGHTED_STEP_PREFIX,
    RewardManager,
)


def test_forward_reset_episodic_and_flush() -> None:
    manager = RewardManager.from_sequence(
        [10.0, -20.0, -1.0, -2.0, -0.5, -0.1, 1000.0],
        num_envs=2,
        device=torch.device("cpu"),
    )

    terms = torch.tensor(
        [
            [1.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    done = torch.tensor([[False], [True]])

    total, info = manager(terms)
    assert total.shape == (2, 1)
    assert abs(total[0].item() + 0.1) < 1e-5
    assert abs(total[1].item() - 1019.8) < 1e-3
    assert info[f"{RAW_PREFIX}progress"].item() == 1.5
    assert info[f"{WEIGHTED_STEP_PREFIX}progress"].item() == 15.0

    manager.reset(done)
    pending = manager.flush()
    assert len(pending) == 7
    values = {t: v for t, v in pending}
    assert values[f"{EPISODIC_PREFIX}progress"] == 20.0
    assert values[f"{EPISODIC_PREFIX}finish"] == 1000.0

    manager.reset()
    assert manager.flush() == []
