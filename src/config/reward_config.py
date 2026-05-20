"""Per-term reward weights (applied in Python to simulator measurements)."""

from __future__ import annotations

from dataclasses import dataclass

from hydra.core.config_store import ConfigStore


@dataclass
class RewardWeightsConfig:
    # Sparse
    boundary: float = -20.0

    # Dense
    progress: float = 10.0
    action_divergence: float = -1.0
    cone_collision: float = -2.0

    def as_sequence(self) -> tuple[float, float, float, float]:
        return (
            self.progress,
            self.boundary,
            self.action_divergence,
            self.cone_collision,
        )


def register_reward_configs(cs: ConfigStore) -> None:
    cs.store(group="rl/reward", name="default", node=RewardWeightsConfig, package="rl.reward")
