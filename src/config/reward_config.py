"""Per-term reward weights (applied in Python to simulator measurements)."""

from __future__ import annotations

from dataclasses import dataclass

from hydra.core.config_store import ConfigStore


@dataclass
class RewardWeightsConfig:
    # Sparse
    boundary: float = -500.0

    # Dense
    progress: float = 2.0
    velocity: float = 0.01  # raw term is forward speed in km/h
    action_divergence: float = 0.5
    action_magnitude: float = 0.1
    cone_collision: float = -0.5
    finish: float = 200.0  # fixed bonus when target laps are completed

    def as_sequence(self) -> tuple[float, float, float, float, float, float, float]:
        return (
            self.progress,
            self.velocity,
            self.boundary,
            self.action_divergence,
            self.action_magnitude,
            self.cone_collision,
            self.finish,
        )


def register_reward_configs(cs: ConfigStore) -> None:
    cs.store(group="rl/reward", name="default", node=RewardWeightsConfig, package="rl.reward")
