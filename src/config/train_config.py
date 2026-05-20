"""Hydra root config: ``sim`` (Madrona) + ``rl`` (SKRL)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hydra.conf import HydraConf, JobConf, RunDir, SweepDir
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from .rl_config import RLConfig, register_rl_configs
from .sim_config import SimConfig, register_sim_configs

__all__ = [
    "RLConfig",
    "SimConfig",
    "TrainConfig",
    "register_train_configs",
]

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_LOG_ROOT = _REPO_ROOT / "data" / "logs"


def _default_hydra_conf() -> HydraConf:
    """Hydra output under repo ``data/logs/`` (absolute paths, cwd-independent)."""
    return HydraConf(
        job=JobConf(chdir=False),
        run=RunDir(dir=str(_LOG_ROOT / "${now:%Y-%m-%d_%H-%M-%S}")),
        sweep=SweepDir(dir=str(_LOG_ROOT / "multirun/${now:%Y-%m-%d_%H-%M-%S}")),
    )


@dataclass
class TrainConfig:
    defaults: list[Any] = field(
        default_factory=lambda: [
            {"sim": "default"},
            {"rl": "default"},
            "_self_",
        ]
    )
    hydra: HydraConf = field(default_factory=_default_hydra_conf)
    sim: SimConfig = MISSING
    rl: RLConfig = MISSING


def register_train_configs() -> None:
    cs = ConfigStore.instance()
    cs.store(name="config", node=TrainConfig)
    register_sim_configs(cs)
    register_rl_configs(cs)


register_train_configs()
