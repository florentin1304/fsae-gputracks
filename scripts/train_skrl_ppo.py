#!/usr/bin/env python3
"""
Train PPO (SKRL) on the batched Madrona racing environment (torch tensors end-to-end; use ``--gpu-sim`` for CUDA sim).

Requires a built Python extension ``_madrona_fsae_tracks_cpp`` and ``PYTHONPATH`` including
``build/`` and ``src/`` (this script prepends them like ``run_straight_demo.py``).

Example:

    pip install -r requirements-rl.txt
    python scripts/train_skrl_ppo.py --timesteps 4096 --num-envs 4 --gpu-sim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _prepend_repo_paths() -> Path:
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "build"))
    sys.path.insert(0, str(repo / "src"))
    return repo


def main() -> None:
    _prepend_repo_paths()

    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.trainers.torch import SequentialTrainer
    from skrl.utils import set_seed
    from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model

    from rl.racing_skrl_env import RacingMadronaTorchEnv, RacingSkrlTorchWrapper

    parser = argparse.ArgumentParser(description="SKRL PPO on fsae-gputracks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Parallel worlds in one Madrona RacingEnv batch.",
    )
    parser.add_argument(
        "--tracks-dir",
        type=str,
        default="",
        help="Track data directory (default: repo data/tracks).",
    )
    parser.add_argument("--max-episode-length", type=int, default=0)
    parser.add_argument("--gpu-sim", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    vec_kw: dict = {
        "num_envs": args.num_envs,
        "max_episode_length": args.max_episode_length,
        "gpu_sim": args.gpu_sim,
        "gpu_id": args.gpu_id,
    }
    if args.tracks_dir:
        vec_kw["tracks_dir"] = args.tracks_dir

    env = RacingSkrlTorchWrapper(RacingMadronaTorchEnv(**vec_kw))

    device = env.device
    models = {
        "policy": gaussian_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=device,
            clip_actions=True,
            network=[
                {
                    "name": "net",
                    "input": "observations",
                    "layers": [256, 256, 2],
                    "activations": ["relu", "relu", ""],
                },
            ],
        ),
        "value": deterministic_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=device,
            network=[
                {
                    "name": "net",
                    "input": "observations",
                    "layers": [256, 256, 1],
                    "activations": ["relu", "relu", ""],
                },
            ],
        ),
    }

    cfg = {
        "rollouts": 128,
        "learning_epochs": 4,
        "mini_batches": 2,
        "discount_factor": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 3e-4,
        "random_timesteps": 0,
        "learning_starts": 0,
        "grad_norm_clip": 0.5,
        "entropy_loss_scale": 0.01,
    }

    memory = RandomMemory(
        memory_size=cfg["rollouts"],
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
        cfg=cfg,
    )

    trainer = SequentialTrainer(
        env=env,
        agents=agent,
        cfg={
            "timesteps": args.timesteps,
            "headless": True,
        },
    )
    trainer.train()
    env.close()


if __name__ == "__main__":
    main()
