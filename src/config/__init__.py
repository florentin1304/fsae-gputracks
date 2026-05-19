"""Hydra structured training configuration (sim + RL)."""

from .done_config import DoneTermsConfig
from .reward_config import RewardWeightsConfig
from .rl_config import RLConfig, register_rl_configs
from .sim_config import SimConfig, register_sim_configs
from .train_config import TrainConfig, register_train_configs

__all__ = [
    "DoneTermsConfig",
    "RewardWeightsConfig",
    "RLConfig",
    "SimConfig",
    "TrainConfig",
    "register_rl_configs",
    "register_sim_configs",
    "register_train_configs",
]
