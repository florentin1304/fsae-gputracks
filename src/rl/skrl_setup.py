"""Helpers for wiring SKRL agents from Hydra configs."""

from __future__ import annotations

from typing import Any

import gymnasium


def apply_ppo_preprocessors(
    agent_cfg: dict[str, Any],
    *,
    preprocessors: dict[str, bool],
    observation_space: gymnasium.Space,
    state_space: gymnasium.Space | None,
    device: str | Any,
) -> None:
    """Attach SKRL preprocessors to a PPO agent cfg dict (mutates *agent_cfg*)."""
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    if preprocessors.get("observation"):
        agent_cfg["observation_preprocessor"] = RunningStandardScaler
        agent_cfg.setdefault("observation_preprocessor_kwargs", {}).update(
            {"size": observation_space, "device": device}
        )

    if preprocessors.get("state"):
        if state_space is None:
            print(
                "[train] rl.ppo.preprocessors.state=true but env has no state_space; "
                "skipping state preprocessor"
            )
        else:
            agent_cfg["state_preprocessor"] = RunningStandardScaler
            agent_cfg.setdefault("state_preprocessor_kwargs", {}).update(
                {"size": state_space, "device": device}
            )

    if preprocessors.get("value"):
        agent_cfg["value_preprocessor"] = RunningStandardScaler
        agent_cfg.setdefault("value_preprocessor_kwargs", {}).update(
            {"size": 1, "device": device}
        )
