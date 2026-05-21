"""Torch-first batched environment + SKRL wrapper (GPU sim stays on GPU; no NumPy on the hot path)."""

from __future__ import annotations

import os
from typing import Any, Sequence

import gymnasium as gym
import torch
from skrl import config
from skrl.envs.wrappers.torch.base import Wrapper
from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space, unflatten_tensorized_space

from env import RacingEnv
from .cone_category import one_hot_cone_categories
from .done import DoneManager
from .reward import RewardManager

__all__ = ["OBS_DIM", "RacingMadronaTorchEnv", "RacingSkrlTorchWrapper"]

OBS_DIM = 4 + 24 * 7 + 50 * 2

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_TRACKS_DIR = os.path.join(_REPO_ROOT, "data", "tracks")


class RacingMadronaTorchEnv:
    """Batched Madrona simulator with :class:`RacingEnv` — tensors live on the sim device (CPU or CUDA)."""

    def __init__(
        self,
        num_envs: int,
        *,
        tracks_dir: str | None = None,
        max_episode_length: int = 0,
        target_laps: int = 2,
        gpu_sim: bool = False,
        gpu_id: int = 0,
        cone_radius_m: float = 0.15,
        vehicle_length_m: float = 2.80,
        vehicle_width_m: float = 1.50,
        vehicle_rear_overhang_m: float = 0.55,
        reward_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        done_enable: Sequence[bool] = (True, True, True),
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")

        self._tracks_dir = os.path.realpath(
            tracks_dir if tracks_dir else _DEFAULT_TRACKS_DIR
        )
        done_bools = tuple(bool(x) for x in done_enable)
        self._race = RacingEnv(
            num_worlds=num_envs,
            tracks_dir=self._tracks_dir,
            max_episode_length=max_episode_length,
            target_laps=target_laps,
            gpu_sim=gpu_sim,
            gpu_id=gpu_id,
            cone_radius_m=cone_radius_m,
            vehicle_length_m=vehicle_length_m,
            vehicle_width_m=vehicle_width_m,
            vehicle_rear_overhang_m=vehicle_rear_overhang_m,
        )

        self.num_envs = num_envs

        dev = self._race.actions.device
        self.device = dev if isinstance(dev, torch.device) else torch.device(str(dev))
        self._rewards = RewardManager.from_sequence(
            reward_weights, num_envs=num_envs, device=self.device
        )
        self._dones = DoneManager.from_bools(done_bools, device=self.device)

        self.single_observation_space = gym.spaces.Box(
            low=-float("inf"),
            high=float("inf"),
            shape=(OBS_DIM,),
            dtype="float32",
        )
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype="float32"
        )

    @property
    def unwrapped(self) -> RacingMadronaTorchEnv:
        return self

    def _obs_tensor(self) -> torch.Tensor:
        ego = self._race.ego_obs
        fc = self._race.front_cones_obs.view(self.num_envs, 24, 4)
        fc = one_hot_cone_categories(fc).reshape(self.num_envs, -1)
        cl = self._race.centerline_obs.reshape(self.num_envs, -1)
        return torch.cat([ego, fc, cl], dim=-1).detach()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if seed is not None:
            torch.manual_seed(int(seed))
        self._race.force_reset[:, 0] = 1
        self._race.apply_reset()
        self._race.compute_observations()
        self._rewards.reset()
        self._dones.reset()
        return self._obs_tensor(), {}

    def step_tensor(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """One RL step: state → rewards → dones → Python mask → reset → observations."""
        if actions.shape != (self.num_envs, 2):
            raise ValueError(
                f"Expected actions shape ({self.num_envs}, 2), got {tuple(actions.shape)}"
            )
        self._race.actions.copy_(actions)
        self._race.step_state()
        self._race.compute_rewards()
        reward_terms = self._race.reward_terms()
        rewards, episode_info = self._rewards(reward_terms)

        self._race.evaluate_dones()
        done_terms = self._race.done_terms()
        terminated, truncated = self._dones(done_terms)
        done = terminated | truncated

        if done.any():
            self._rewards.reset(done)
            self._race.set_reset_mask(self._dones.should_reset(done_terms))
            self._race.apply_reset()

        self._race.compute_observations()

        obs = self._obs_tensor().clone()
        return obs, rewards, terminated.detach(), truncated.detach(), {"episode": episode_info}

    def render_frame(self, world: int = 0, width: int = 640, height: int = 640):
        return self._race.render_frame(world=world, width=width, height=height)

    def flush_metrics(self, *, include_dones: bool = False) -> list[tuple[str, float]]:
        """Pending episodic rewards; optional done mix (percent) for the collection period."""
        logs = self._rewards.flush()
        if include_dones:
            logs.extend(self._dones.flush())
        return logs

    def close(self) -> None:
        self._race.close()


class RacingSkrlTorchWrapper(Wrapper):
    """SKRL torch wrapper for :class:`RacingMadronaTorchEnv`."""

    def __init__(self, env: RacingMadronaTorchEnv) -> None:
        super().__init__(env)
        self._seed = config.torch.key
        self._reset_once = True
        self._observations: torch.Tensor | None = None
        self._info: dict[str, Any] = {}
        self._vectorized = env.num_envs > 1

    @property
    def observation_space(self) -> gym.Space:
        return self._env.single_observation_space

    @property
    def action_space(self) -> gym.Space:
        return self._env.single_action_space

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        actions = unflatten_tensorized_space(self.action_space, actions)
        with torch.no_grad():
            obs, reward, terminated, truncated, self._info = self._env.step_tensor(actions)

        self._observations = flatten_tensorized_space(
            tensorize_space(self.observation_space, obs, device=self.device)
        )
        return (
            self._observations,
            reward.view(-1, 1),
            terminated.view(-1, 1),
            truncated.view(-1, 1),
            self._info,
        )

    def state(self) -> torch.Tensor | None:
        return None

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._vectorized:
            if self._reset_once:
                observations, self._info = self._env.reset(seed=self._seed)
                self._observations = flatten_tensorized_space(
                    tensorize_space(self.observation_space, observations, device=self.device)
                )
                self._reset_once = False
                self._seed = None
            return self._observations, self._info

        observations, self._info = self._env.reset(seed=self._seed)
        self._observations = flatten_tensorized_space(
            tensorize_space(self.observation_space, observations, device=self.device)
        )
        self._seed = None
        return self._observations, self._info

    def render(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self._env.render_frame(world=0)
        except Exception:
            return None

    def flush_metrics(self, *, include_dones: bool = False) -> list[tuple[str, float]]:
        return self._env.flush_metrics(include_dones=include_dones)

    def close(self) -> None:
        self._env.close()
