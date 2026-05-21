#!/usr/bin/env python3
"""
Train PPO (SKRL) on the batched Madrona racing environment (torch tensors end-to-end).

Requires a built Python extension ``_madrona_fsae_tracks_cpp`` and ``PYTHONPATH`` including
``build/`` and ``src/`` (this script prepends them like ``run_straight_demo.py``).

Configuration uses Hydra structured configs (dataclasses, no YAML) in ``config/``:
  - ``sim`` — Madrona worlds, tracks, episode limits, GPU sim  (``config.sim_config``)
  - ``rl``  — SKRL PPO, policy/value nets, trainer, video     (``config.rl_config``)

Examples:

    pip install -r requirements-rl.txt
    python scripts/train_skrl_ppo.py
    python scripts/train_skrl_ppo.py sim=gpu rl.trainer.timesteps=4096
    python scripts/train_skrl_ppo.py sim.num_envs=8 sim.gpu_sim=true rl/video=enabled
    python scripts/train_skrl_ppo.py rl/ppo=kl_adaptive rl.ppo.learning_rate=3e-5
    python scripts/train_skrl_ppo.py rl/ppo=with_preprocessors
    python scripts/train_skrl_ppo.py rl.ppo.preprocessors.observation=true rl.ppo.preprocessors.value=true
"""
# CUDA_HOME=/usr/local/cuda bash scripts/rebuild.sh


from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf


def _prepend_repo_paths() -> Path:
    repo = Path(__file__).resolve().parent.parent
    os.chdir(repo)
    sys.path.insert(0, str(repo / "build"))
    sys.path.insert(0, str(repo / "src"))
    return repo


_prepend_repo_paths()

from config.train_config import TrainConfig  # noqa: E402


@hydra.main(version_base=None, config_path=None, config_name="config")
def main(cfg: TrainConfig) -> None:
    repo = Path(__file__).resolve().parent.parent

    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from rl.trainers import LoggingSequentialTrainer
    from skrl.utils import set_seed
    from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model

    from rl.racing_skrl_env import RacingSkrlTorchWrapper
    from rl.skrl_setup import apply_ppo_preprocessors
    from rl.wrappers import VideoRecordingWrapper

    run_dir = HydraConfig.get().runtime.output_dir
    print(f"[train] Run logs → {run_dir}")
    print(OmegaConf.to_yaml(OmegaConf.structured(cfg)))

    set_seed(cfg.rl.seed)

    reward_cfg = OmegaConf.to_object(cfg.rl.reward)
    done_cfg = OmegaConf.to_object(cfg.rl.done)
    env = RacingSkrlTorchWrapper(
        instantiate(
            cfg.sim,
            reward_weights=reward_cfg.as_sequence(),
            done_enable=done_cfg.as_bools(),
        )
    )

    if cfg.rl.video.enabled:
        if cfg.rl.video.run_name:
            run_dir = str(repo / "data" / "logs" / cfg.rl.video.run_name)
        env = VideoRecordingWrapper(
            env,
            run_dir=run_dir,
            record_every=cfg.rl.video.record_every,
            record_length=cfg.rl.video.record_length,
            fps=cfg.rl.video.record_fps,
        )
        print(
            f"[VideoRecorder] logs → {run_dir}\n"
            f"                clip every {cfg.rl.video.record_every} steps, "
            f"{cfg.rl.video.record_length} frames @ {cfg.rl.video.record_fps} fps"
        )

    device = env.device
    policy_net = OmegaConf.to_container(cfg.rl.model.policy, resolve=True)
    value_net = OmegaConf.to_container(cfg.rl.model.value, resolve=True)

    models = {
        "policy": gaussian_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=device,
            clip_actions=cfg.rl.model.clip_actions,
            initial_log_std=cfg.rl.model.initial_log_std,
            min_log_std=cfg.rl.model.min_log_std,
            max_log_std=cfg.rl.model.max_log_std,
            network=[policy_net],
        ),
        "value": deterministic_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=device,
            network=[value_net],
        ),
    }

    agent_cfg = OmegaConf.to_container(cfg.rl.ppo, resolve=True)
    experiment = agent_cfg.pop("experiment", {})
    experiment["directory"] = run_dir
    agent_cfg["experiment"] = experiment
    print(
        f"[train] SKRL TensorBoard + checkpoints → "
        f"{os.path.normpath(os.path.join(experiment['directory'], experiment.get('experiment_name', '.')))}"
    )

    sched = agent_cfg.pop("learning_rate_scheduler", None)
    if sched is not None:
        agent_cfg["learning_rate_scheduler"] = get_class(sched)
    sched_kw = agent_cfg.pop("learning_rate_scheduler_kwargs", None)
    if sched_kw is not None:
        agent_cfg["learning_rate_scheduler_kwargs"] = sched_kw

    preprocessors = agent_cfg.pop("preprocessors", {})
    apply_ppo_preprocessors(
        agent_cfg,
        preprocessors=preprocessors,
        observation_space=env.observation_space,
        state_space=env.state_space,
        device=device,
    )

    memory = RandomMemory(
        memory_size=agent_cfg["rollouts"],
        num_envs=env.num_envs,
        device=device,
    )

    agent = PPO(
        models=models,
        memory=memory,
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        device=device,
        cfg=agent_cfg,
    )

    trainer = LoggingSequentialTrainer(
        env=env,
        agents=agent,
        cfg=OmegaConf.to_container(cfg.rl.trainer, resolve=True),
    )
    trainer.train()
    env.close()


if __name__ == "__main__":
    main()
