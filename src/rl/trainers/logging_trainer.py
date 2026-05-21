"""Sequential trainer with per-term reward and termination TensorBoard metrics."""

from __future__ import annotations

import sys

import torch
import tqdm

from skrl.trainers.torch import SequentialTrainer
from skrl.utils import ScopedTimer


class LoggingSequentialTrainer(SequentialTrainer):
    """Like :class:`~skrl.trainers.torch.SequentialTrainer`, plus env metric drains."""

    def _write_interval_due(self, timestep: int) -> bool:
        wi = self.agents.write_interval
        if wi == "auto" or wi <= 0:
            return False
        return timestep > 0 and not (timestep + 1) % int(wi)

    def _log_flushed_metrics(self, timestep: int) -> None:
        flush = getattr(self.env, "flush_metrics", None)
        if flush is None:
            return
        for tag, value in flush(include_dones=self._write_interval_due(timestep)):
            self.agents.track_data(tag, value)

    def train(self) -> None:
        if self.num_simultaneous_agents != 1:
            super().train()
            return

        # Required for PPO::post_interaction to run update() and log Loss / Policy / Learning.
        self.agents.enable_training_mode(True)

        observations, infos = self.env.reset()
        states = self.env.state()

        for timestep in tqdm.tqdm(
            range(self.cfg.timesteps),
            disable=self.cfg.disable_progressbar,
            file=sys.stdout,
        ):
            self.agents.pre_interaction(timestep=timestep, timesteps=self.cfg.timesteps)

            with torch.no_grad():
                with ScopedTimer() as timer:
                    actions, outputs = self.agents.act(
                        observations, states, timestep=timestep, timesteps=self.cfg.timesteps
                    )
                    self.agents.track_data("Stats / Inference time (ms)", timer.elapsed_time_ms)

                with ScopedTimer() as timer:
                    next_observations, rewards, terminated, truncated, infos = self.env.step(
                        actions
                    )
                    next_states = self.env.state()
                    self.agents.track_data("Stats / Env stepping time (ms)", timer.elapsed_time_ms)

                if not self.cfg.headless and not timestep % self.cfg.render_interval:
                    self.env.render()

                self.agents.record_transition(
                    observations=observations,
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    next_observations=next_observations,
                    next_states=next_states,
                    terminated=terminated,
                    truncated=truncated,
                    infos=infos,
                    timestep=timestep,
                    timesteps=self.cfg.timesteps,
                )

                if self.cfg.environment_info in infos:
                    for k, v in infos[self.cfg.environment_info].items():
                        if isinstance(v, torch.Tensor) and v.numel() == 1:
                            self.agents.track_data(
                                k if "/" in k else f"Info / {k}", v.item()
                            )

                self._log_flushed_metrics(timestep)

            self.agents.post_interaction(timestep=timestep, timesteps=self.cfg.timesteps)

            if self.env.num_envs > 1:
                observations = next_observations
                states = next_states
            else:
                raise RuntimeError("Sequential trainer is not supported for single environment")
