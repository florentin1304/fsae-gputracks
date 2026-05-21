"""Reinforcement-learning settings (SKRL PPO, networks, trainer, logging).

Hydra presets use slash syntax (e.g. ``rl/ppo=kl_adaptive``, ``rl/ppo=with_preprocessors``,
``rl/video=enabled``); field overrides use dots (e.g. ``rl.ppo.learning_rate=3e-5``,
``rl.ppo.preprocessors.observation=true``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import math

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from .done_config import DoneTermsConfig
from .reward_config import RewardWeightsConfig


@dataclass
class PolicyNetConfig:
    name: str = "net"
    input: str = "observations"
    layers: list[int] = field(default_factory=lambda: [256, 256, 2])
    activations: list[str] = field(default_factory=lambda: ["relu", "relu", "tanh"])


@dataclass
class ValueNetConfig:
    name: str = "net"
    input: str = "observations"
    layers: list[int] = field(default_factory=lambda: [256, 256, 1])
    activations: list[str] = field(default_factory=lambda: ["relu", "relu", ""])


@dataclass
class ModelConfig:
    clip_actions: bool = True
    initial_log_std: float = math.log(0.18)
    min_log_std: float = math.log(0.02)
    max_log_std: float = math.log(0.5)
    policy: PolicyNetConfig = field(default_factory=PolicyNetConfig)
    value: ValueNetConfig = field(default_factory=ValueNetConfig)


@dataclass
class LearningRateSchedulerKwargs:
    kl_threshold: float = 0.02
    lr_factor: float = 1.01
    min_lr: float = 1e-6
    max_lr: float = 5e-4


@dataclass
class PreprocessorsConfig:
    """SKRL RunningStandardScaler toggles (obs / privileged state / value targets)."""

    observation: bool = True
    state: bool = True
    value: bool = True


@dataclass
class ExperimentConfig:
    """SKRL experiment logging (TensorBoard + checkpoints under the Hydra run dir)."""

    directory: str = ""
    experiment_name: str = "."
    # SKRL accepts int or "auto"; use str|int (not Literal) for OmegaConf structured configs
    write_interval: int | str = "auto"
    checkpoint_interval: int | str = "auto"
    store_separately: bool = False
    wandb: bool = False


@dataclass
class PPOConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    preprocessors: PreprocessorsConfig = field(default_factory=PreprocessorsConfig)
    rollouts: int = 32
    learning_epochs: int = 3
    mini_batches: int = 8
    discount_factor: float = 0.999
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    kl_threshold: float = 0.03
    learning_rate_scheduler: Optional[str] = (
        "skrl.resources.schedulers.torch.KLAdaptiveLR"
    )
    learning_rate_scheduler_kwargs: Optional[LearningRateSchedulerKwargs] = \
        LearningRateSchedulerKwargs(
            kl_threshold=0.02,
            lr_factor=1.001,
            min_lr=1e-6,
            max_lr=5e-4,
        )
    random_timesteps: int = 0
    learning_starts: int = 0
    grad_norm_clip: float = 0.5
    entropy_loss_scale: float = -0.003

@dataclass
class TrainerConfig:
    timesteps: int = 250_000
    headless: bool = True


@dataclass
class VideoConfig:
    enabled: bool = True
    run_name: str = ""
    record_every: int = 25_000
    record_length: int = 1000
    record_fps: int = 20


@dataclass
class RLConfig:
    """SKRL training stack (agent, models, run loop, optional video logging)."""

    defaults: list[Any] = field(
        default_factory=lambda: [
            {"ppo": "default"},
            {"model": "default"},
            {"trainer": "default"},
            {"video": "disabled"},
            {"reward": "default"},
            {"done": "default"},
            "_self_",
        ]
    )
    seed: int = 0
    ppo: PPOConfig = MISSING
    model: ModelConfig = MISSING
    trainer: TrainerConfig = MISSING
    video: VideoConfig = MISSING
    reward: RewardWeightsConfig = MISSING
    done: DoneTermsConfig = MISSING


def register_rl_configs(cs: ConfigStore) -> None:
    from .done_config import register_done_configs
    from .reward_config import register_reward_configs

    cs.store(group="rl", name="default", node=RLConfig)
    register_reward_configs(cs)
    register_done_configs(cs)
    cs.store(group="rl/ppo", name="default", node=PPOConfig, package="rl.ppo")
    cs.store(
        group="rl/ppo",
        name="kl_adaptive",
        node=PPOConfig(
            kl_threshold=0.02,
            learning_rate_scheduler="skrl.resources.schedulers.torch.KLAdaptiveLR",
            learning_rate_scheduler_kwargs=LearningRateSchedulerKwargs(
                kl_threshold=0.02,
                lr_factor=1.001,
                min_lr=1e-6,
                max_lr=1e-3,
            ),
        ),
        package="rl.ppo",
    )
    cs.store(
        group="rl/ppo",
        name="with_preprocessors",
        node=PPOConfig(
            preprocessors=PreprocessorsConfig(
                observation=True,
                state=True,
                value=True,
            ),
        ),
        package="rl.ppo",
    )
    cs.store(group="rl/model", name="default", node=ModelConfig, package="rl.model")
    cs.store(
        group="rl/trainer", name="default", node=TrainerConfig, package="rl.trainer"
    )
    cs.store(
        group="rl/video",
        name="disabled",
        node=VideoConfig(enabled=False),
        package="rl.video",
    )
    cs.store(
        group="rl/video",
        name="enabled",
        node=VideoConfig(
            enabled=True,
            run_name="",
            record_every=2500,
            record_length=500,
            record_fps=20,
        ),
        package="rl.video",
    )
