"""SKRL torch adapters for the Madrona racing simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "OBS_DIM",
    "RacingMadronaTorchEnv",
    "RacingSkrlTorchWrapper",
    "VideoRecordingWrapper",
]

if TYPE_CHECKING:
    from .racing_skrl_env import OBS_DIM, RacingMadronaTorchEnv, RacingSkrlTorchWrapper
    from .wrappers import VideoRecordingWrapper


def __getattr__(name: str) -> Any:
    if name in ("OBS_DIM", "RacingMadronaTorchEnv", "RacingSkrlTorchWrapper"):
        from .racing_skrl_env import OBS_DIM, RacingMadronaTorchEnv, RacingSkrlTorchWrapper

        return {
            "OBS_DIM": OBS_DIM,
            "RacingMadronaTorchEnv": RacingMadronaTorchEnv,
            "RacingSkrlTorchWrapper": RacingSkrlTorchWrapper,
        }[name]
    if name == "VideoRecordingWrapper":
        from .wrappers import VideoRecordingWrapper

        return VideoRecordingWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
