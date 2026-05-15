"""Simulation / environment settings (Madrona ``RacingEnv``, tracks, GPU exec)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from hydra.core.config_store import ConfigStore


@dataclass
class SimConfig:
    _target_: str = "rl.racing_skrl_env.RacingMadronaTorchEnv"
    num_envs: int = 4
    tracks_dir: Optional[str] = None
    max_episode_length: int = 600
    target_laps: int = 2
    gpu_sim: bool = False
    gpu_id: int = 0


def register_sim_configs(cs: ConfigStore) -> None:
    cs.store(group="sim", name="default", node=SimConfig)
    cs.store(group="sim", name="gpu", node=SimConfig(gpu_sim=True, gpu_id=0))
