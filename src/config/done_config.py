"""Per-term done enable flags (Python-only; OR-aggregated, then written to ``reset_tensor``)."""

from __future__ import annotations

from dataclasses import dataclass

from hydra.core.config_store import ConfigStore


@dataclass
class DoneTermsConfig:
    step_limit: bool = True
    laps_complete: bool = True
    out_of_bounds: bool = True

    def as_bools(self) -> tuple[bool, bool, bool]:
        return (self.step_limit, self.laps_complete, self.out_of_bounds)


def register_done_configs(cs: ConfigStore) -> None:
    cs.store(group="rl/done", name="default", node=DoneTermsConfig, package="rl.done")
