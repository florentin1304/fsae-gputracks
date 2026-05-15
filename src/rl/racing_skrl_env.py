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
from .reward import WeightedReward

__all__ = ["OBS_DIM", "RacingMadronaTorchEnv", "RacingSkrlTorchWrapper"]

# ego_obs [4] + front_cones_obs [15, 4] + centerline_obs [50, 2]  (all flattened)
OBS_DIM = 4 + 15 * 4 + 50 * 2

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_TRACKS_DIR = os.path.join(_REPO_ROOT, "data", "tracks")


class RacingMadronaTorchEnv:
    """Batched Madrona simulator with :class:`RacingEnv` — tensors live on the sim device (CPU or CUDA).

    This is **not** a Gymnasium ``Env``; it is the backend for :class:`RacingSkrlTorchWrapper`, which
    speaks SKRL's tensor API directly (like ManiSkill), avoiding NumPy copies and keeping parallel
    worlds in a single GPU simulation when ``gpu_sim=True``.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        tracks_dir: str | None = None,
        max_episode_length: int = 0,
        target_laps: int = 2,
        gpu_sim: bool = False,
        gpu_id: int = 0,
        reward_weights: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")

        self._tracks_dir = os.path.realpath(
            tracks_dir if tracks_dir else _DEFAULT_TRACKS_DIR
        )
        self._race = RacingEnv(
            num_worlds=num_envs,
            tracks_dir=self._tracks_dir,
            max_episode_length=max_episode_length,
            target_laps=target_laps,
            gpu_sim=gpu_sim,
            gpu_id=gpu_id,
        )

        self.num_envs = num_envs

        dev = self._race.actions.device
        self.device = dev if isinstance(dev, torch.device) else torch.device(str(dev))
        self._reward = WeightedReward.from_sequence(
            reward_weights, device=self.device
        )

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
        fc = self._race.front_cones_obs.reshape(self.num_envs, -1)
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
        self._race.step()
        return self._obs_tensor(), {}

    def step_tensor(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """One simulator step. ``actions`` must be ``(num_envs, 2)`` on the sim device."""
        if actions.shape != (self.num_envs, 2):
            raise ValueError(
                f"Expected actions shape ({self.num_envs}, 2), got {tuple(actions.shape)}"
            )
        self._race.actions.copy_(actions)
        self._race.step()

        obs = self._obs_tensor().clone()
        terms = self._race.reward_terms()
        rewards = self._reward(terms)
        terminated = (self._race.dones[:, 0] > 0.5).detach().unsqueeze(-1).clone()
        truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=terminated.device).clone()
        return obs, rewards, terminated, truncated, {}

    def render_frame(self, world: int = 0, width: int = 640, height: int = 640):  # -> np.ndarray (H, W, 3) uint8
        """Return an offscreen ``(H, W, 3)`` uint8 RGB frame for *world*."""
        return self._race.render_frame(world=world, width=width, height=height)

    def close(self) -> None:
        self._race.close()


class RacingSkrlTorchWrapper(Wrapper):
    """SKRL torch :class:`~skrl.envs.wrappers.torch.base.Wrapper` for :class:`RacingMadronaTorchEnv`.

    Pass this to :class:`skrl.trainers.torch.sequential.SequentialTrainer` **without** ``wrap_env``:
    tensor observations and parallel envs are handled like ManiSkill (no Gymnasium NumPy bridge).
    """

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

    def render(self, *args: Any, **kwargs: Any) -> "Any":
        """Return an offscreen ``(H, W, 3)`` uint8 RGB frame for world 0, or None on error."""
        try:
            return self._env.render_frame(world=2)
        except Exception:
            return None

    def close(self) -> None:
        self._env.close()
