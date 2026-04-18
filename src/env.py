"""Python wrapper around the Madrona racing simulator (C++ extension `_madrona_simple_example_cpp`)."""

import os

from _madrona_simple_example_cpp import RacingSimulator, madrona

__all__ = ["RacingEnv"]

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_TRACKS_DIR = os.path.join(_REPO_ROOT, "data", "tracks")


class RacingEnv:
    """Thin Python wrapper around the Madrona 2D racing simulator.

    Track data is loaded automatically from JSON files on disk.
    World i uses  <tracks_dir>/track_{i % N}/track.json  where N is the
    total number of available track directories.

    Parameters
    ----------
    num_worlds : int
        Number of parallel simulation instances.
    tracks_dir : str, optional
        Path to the directory containing track_XXXXXX sub-directories.
        Defaults to the repo's data/tracks folder.
    max_episode_length : int
        Maximum steps before an episode is forcibly reset (0 = unlimited).
    gpu_sim : bool
        Use CUDA execution when True, CPU otherwise.
    gpu_id : int
        GPU device index (only used when gpu_sim=True).
    """

    def __init__(
        self,
        num_worlds: int,
        tracks_dir: str = _DEFAULT_TRACKS_DIR,
        max_episode_length: int = 0,
        gpu_sim: bool = False,
        gpu_id: int = 0,
    ):
        self.num_worlds = num_worlds
        self.tracks_dir = os.path.realpath(tracks_dir)

        self.sim = RacingSimulator(
            tracks_dir=self.tracks_dir,
            max_episode_length=int(max_episode_length),
            exec_mode=madrona.ExecMode.CUDA if gpu_sim else madrona.ExecMode.CPU,
            num_worlds=int(num_worlds),
            gpu_id=int(gpu_id),
        )

        # PyTorch tensors backed directly by the simulator's memory.
        self.force_reset = self.sim.reset_tensor().to_torch()  # [W, 1] int32
        self.actions = self.sim.action_tensor().to_torch()  # [W, 2] float32
        self.positions = self.sim.position_tensor().to_torch()  # [W, 2] float32
        self.velocities = self.sim.velocity_tensor().to_torch()  # [W, 2] float32
        self.headings = self.sim.heading_tensor().to_torch()  # [W, 1] float32
        self.ego_obs = self.sim.ego_observation_tensor().to_torch()  # [W, 6]
        self.front_cones_obs = (
            self.sim.front_cones_observation_tensor().to_torch()
        )  # [W, 10, 4]  forward, lateral, distance, side
        self.rewards = self.sim.reward_tensor().to_torch()  # [W, 1] float32
        self.dones = self.sim.done_tensor().to_torch()  # [W, 1] float32

    def step(self):
        """Advance all worlds by one timestep."""
        self.sim.step()
