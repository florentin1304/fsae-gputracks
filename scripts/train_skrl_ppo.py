#!/usr/bin/env python3
"""
Train PPO (SKRL) on the batched Madrona racing environment (torch tensors end-to-end; use ``--gpu-sim`` for CUDA sim).

Requires a built Python extension ``_madrona_fsae_tracks_cpp`` and ``PYTHONPATH`` including
``build/`` and ``src/`` (this script prepends them like ``run_straight_demo.py``).

Example:

    pip install -r requirements-rl.txt
    python scripts/train_skrl_ppo.py --timesteps 4096 --num-envs 4 --gpu-sim
"""
# CUDA_HOME=/usr/local/cuda bash scripts/rebuild.sh


from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _prepend_repo_paths() -> Path:
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "build"))
    sys.path.insert(0, str(repo / "src"))
    return repo


def main() -> None:
    repo = _prepend_repo_paths()

    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.resources.schedulers.torch import KLAdaptiveLR
    from skrl.trainers.torch import SequentialTrainer
    from skrl.utils import set_seed
    from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model

    from rl.racing_skrl_env import RacingMadronaTorchEnv, RacingSkrlTorchWrapper
    from rl.wrappers import VideoRecordingWrapper

    parser = argparse.ArgumentParser(description="SKRL PPO on fsae-gputracks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=10_000)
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
    parser.add_argument("--max-episode-length", type=int, default=600)
    parser.add_argument(
        "--target-laps",
        type=int,
        default=2,
        help="Episode ends after this many completed laps (mid then start).",
    )
    parser.add_argument("--gpu-sim", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    # PPO KL / learning-rate scheduling
    parser.add_argument(
        "--kl-threshold",
        type=float,
        default=0.02,
        help=(
            "KL divergence threshold used for PPO early stopping and "
            "KLAdaptiveLR learning-rate scheduling."
        ),
    )
    # Video recording
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Wrap env with VideoRecordingWrapper to save periodic clips.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help=(
            "Run name used for log directory data/logs/{run_name}/ "
            "(default: auto-generated timestamp)."
        ),
    )
    parser.add_argument(
        "--record-every",
        type=int,
        default=2500,
        help="Record a clip every N env.step() calls (default: 500).",
    )
    parser.add_argument(
        "--record-length",
        type=int,
        default=500,
        help="Number of frames per clip (default: 100).",
    )
    parser.add_argument(
        "--record-fps",
        type=int,
        default=20,
        help="Frames-per-second of recorded video (default: 15).",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    vec_kw: dict = {
        "num_envs": args.num_envs,
        "max_episode_length": args.max_episode_length,
        "target_laps": args.target_laps,
        "gpu_sim": args.gpu_sim,
        "gpu_id": args.gpu_id,
    }
    if args.tracks_dir:
        vec_kw["tracks_dir"] = args.tracks_dir

    env = RacingSkrlTorchWrapper(RacingMadronaTorchEnv(**vec_kw))

    if args.record_video:
        run_name = args.run_name or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir = str(repo / "data" / "logs" / run_name)
        env = VideoRecordingWrapper(
            env,
            run_dir=run_dir,
            record_every=args.record_every,
            record_length=args.record_length,
            fps=args.record_fps,
        )
        print(
            f"[VideoRecorder] run={run_name!r}  logs → {run_dir}\n"
            f"                clip every {args.record_every} steps, "
            f"{args.record_length} frames @ {args.record_fps} fps"
        )

    device = env.device
    models = {
        "policy": gaussian_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=device,
            clip_actions=True,
            initial_log_std=-2.12,
            network=[
                {
                    "name": "net",
                    "input": "observations",
                    "layers": [256, 256, 2],
                    "activations": ["tanh", "tanh", "tanh"],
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
                    "activations": ["tanh", "tanh", ""],
                },
            ],
        ),
    }

    cfg = {
        "rollouts": 16,
        "learning_epochs": 1,
        "mini_batches": 16,
        "discount_factor": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 1e-5,
        # Early stop PPO update epochs if the policy moves too far
        # "kl_threshold": args.kl_threshold,
        # Adapt learning rate based on observed KL divergence
        # "learning_rate_scheduler": KLAdaptiveLR,
        # "learning_rate_scheduler_kwargs": {
        #     "kl_threshold": args.kl_threshold,
        #     "lr_factor": 1.01,
        # },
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
