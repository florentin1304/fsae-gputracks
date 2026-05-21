"""Simulation / environment settings (Madrona ``RacingEnv``, tracks, GPU exec)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from hydra.core.config_store import ConfigStore


@dataclass
class SimConfig:
    _target_: str = "rl.racing_skrl_env.RacingMadronaTorchEnv"
    num_envs: int = 2048
    tracks_dir: Optional[str] = None
    max_episode_length: int = 2000
    target_laps: int = 2
    gpu_sim: bool = True
    gpu_id: int = 0
    # Cone collision reward: oriented vehicle rectangle vs circular cones
    # (rear-axle pose; see src/sim/rewards/cone_collision.hpp).
    cone_radius_m: float = 0.15
    vehicle_length_m: float = 2.80
    vehicle_width_m: float = 1.50
    vehicle_rear_overhang_m: float = 0.55


def register_sim_configs(cs: ConfigStore) -> None:
    cs.store(group="sim", name="default", node=SimConfig)
    cs.store(group="sim", name="cpu", node=SimConfig(gpu_sim=False))
