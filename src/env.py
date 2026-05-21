"""Python wrapper around the Madrona racing simulator (C++ extension `_madrona_fsae_tracks_cpp`)."""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch
import _madrona_fsae_tracks_cpp as _madrona_ext

RacingSimulator = _madrona_ext.RacingSimulator
madrona = _madrona_ext.madrona
# Exposed in bindings.cpp; absent on extension modules built before that change.
cuda_sim_supported: bool = bool(
    getattr(_madrona_ext, "cuda_sim_supported", False)
)

__all__ = ["RacingEnv", "cuda_sim_supported"]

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
    target_laps : int
        Number of completed laps (mid checkpoint, then start/finish) before
        episode termination.
    gpu_sim : bool
        Use CUDA execution when True, CPU otherwise.
    gpu_id : int
        GPU device index (only used when gpu_sim=True).
    cone_radius_m : float
        Effective cone radius for collision checks (meters).
    vehicle_length_m : float
        Vehicle bumper-to-bumper length (meters).
    vehicle_width_m : float
        Vehicle width (meters).
    vehicle_rear_overhang_m : float
        Distance from rear axle to rear bumper (meters).
    """

    def __init__(
        self,
        num_worlds: int,
        tracks_dir: str = _DEFAULT_TRACKS_DIR,
        max_episode_length: int = 0,
        target_laps: int = 2,
        gpu_sim: bool = False,
        gpu_id: int = 0,
        cone_radius_m: float = 0.15,
        vehicle_length_m: float = 2.80,
        vehicle_width_m: float = 1.50,
        vehicle_rear_overhang_m: float = 0.55,
    ):
        self.num_worlds = num_worlds
        self.tracks_dir = os.path.realpath(tracks_dir)
        self.target_laps = int(target_laps)

        if gpu_sim and not cuda_sim_supported:
            raise RuntimeError(
                "GPU simulation was requested (gpu_sim=True), but this "
                "_madrona_fsae_tracks_cpp build has no CUDA simulator support "
                "(rebuild after a git pull if you expect GPU). "
                "Use CUDA Toolkit 12+ and rebuild so the Madrona MWGPU target is "
                "enabled, or set gpu_sim=False for CPU simulation."
            )

        self.sim = RacingSimulator(
            tracks_dir=self.tracks_dir,
            max_episode_length=int(max_episode_length),
            target_laps=self.target_laps,
            exec_mode=madrona.ExecMode.CUDA if gpu_sim else madrona.ExecMode.CPU,
            num_worlds=int(num_worlds),
            gpu_id=int(gpu_id),
            cone_radius_m=float(cone_radius_m),
            vehicle_length_m=float(vehicle_length_m),
            vehicle_width_m=float(vehicle_width_m),
            vehicle_rear_overhang_m=float(vehicle_rear_overhang_m),
        )

        # PyTorch tensors backed directly by the simulator's memory.
        self.force_reset = self.sim.reset_tensor().to_torch()  # [W, 1] int32
        self.actions = self.sim.action_tensor().to_torch()  # [W, 2] float32
        self.positions = self.sim.position_tensor().to_torch()  # [W, 2] float32
        self.velocities = self.sim.velocity_tensor().to_torch()  # [W, 2] float32
        self.headings = self.sim.heading_tensor().to_torch()  # [W, 1] float32
        self.ego_obs = self.sim.ego_observation_tensor().to_torch()  # [W, 4]  speed, acceleration, steering, yaw_rate
        self.front_cones_obs = (
            self.sim.front_cones_observation_tensor().to_torch()
        )  # [W, 24, 4]  forward, lateral, distance, category
        self.centerline_obs = (
            self.sim.centerline_observation_tensor().to_torch()
        )  # [W, 50, 2]  forward, lateral  (next 50 centerline pts in ego frame)
        self.progress_reward = self.sim.progress_reward_tensor().to_torch()  # [W, 1]
        self.velocity_reward = self.sim.velocity_reward_tensor().to_torch()  # [W, 1] km/h
        self.boundary_penalty = self.sim.boundary_penalty_tensor().to_torch()  # [W, 1]
        self.action_divergence_penalty = (
            self.sim.action_divergence_penalty_tensor().to_torch()
        )  # [W, 1]
        self.action_magnitude_penalty = (
            self.sim.action_magnitude_penalty_tensor().to_torch()
        )  # [W, 1]
        self.cone_collision_penalty = (
            self.sim.cone_collision_penalty_tensor().to_torch()
        )  # [W, 1]
        self.finish_reward = self.sim.finish_reward_tensor().to_torch()  # [W, 1]
        self.step_limit_reached = self.sim.step_limit_reached_tensor().to_torch()
        self.laps_complete = self.sim.laps_complete_tensor().to_torch()
        self.out_of_bounds = self.sim.out_of_bounds_tensor().to_torch()
        self.dones = self.sim.done_tensor().to_torch()  # [W, 1] episode reset flag
        self.lap_counts = self.sim.lap_count_tensor().to_torch()  # [W, 1] int32

        self._render_handle: Optional[Any] = None
        self._frame_renderers: dict = {}

    def reward_terms(self) -> torch.Tensor:
        """Per-term simulator measurements ``[num_worlds, 7]``."""
        return torch.cat(
            (
                self.progress_reward,
                self.velocity_reward,
                self.boundary_penalty,
                self.action_divergence_penalty,
                self.action_magnitude_penalty,
                self.cone_collision_penalty,
                self.finish_reward,
            ),
            dim=-1,
        )

    def done_terms(self) -> torch.Tensor:
        """Per-term done measurements ``[num_worlds, 3]`` (step_limit, laps_complete, out_of_bounds)."""
        return torch.cat(
            (
                self.step_limit_reached.to(torch.float32),
                self.laps_complete.to(torch.float32),
                self.out_of_bounds.to(torch.float32),
            ),
            dim=-1,
        )

    def step_state(self) -> None:
        self.sim.step_state()

    def compute_rewards(self) -> None:
        self.sim.compute_rewards()

    def evaluate_dones(self) -> None:
        self.sim.evaluate_dones()

    def apply_reset(self) -> None:
        self.sim.apply_reset()

    def compute_observations(self) -> None:
        self.sim.compute_observations()

    def set_reset_mask(self, mask: torch.Tensor) -> None:
        """Write ``reset_tensor`` ``[num_worlds, 1]`` (bool or float) before :meth:`apply_reset`."""
        self.force_reset[:, 0] = mask.reshape(self.num_worlds).to(
            dtype=self.force_reset.dtype
        )

    def step(self) -> None:
        """Full sim tick without Python done masking (demo / manual control)."""
        self.step_state()
        self.compute_rewards()
        self.evaluate_dones()
        self.apply_reset()
        self.compute_observations()

    def _lap_count(self, widx: int) -> int:
        lc = self.lap_counts[widx, 0].detach()
        if lc.is_cuda:
            torch.cuda.synchronize()
            lc = lc.cpu()
        return int(lc.numpy().reshape(-1)[0])

    def _observed_cones(self, widx: int):
        """Return an Nx3 float64 array of observed cones for world *widx*: x, y, category.

        Each cone in ``front_cones_obs[widx]`` encodes ``[forward, lateral, dist, category]``
        in the ego frame (forward along heading, lateral positive = left).  Slots with
        ``dist == 0`` are padding and are excluded.  Category: 0 unknown, 1 left, 2 right, 3 orange.
        """
        import numpy as np

        obs = self.front_cones_obs[widx].detach()
        if obs.is_cuda:
            torch.cuda.synchronize()
            obs = obs.cpu()
        obs_np = obs.numpy()  # [24, 4]

        valid = obs_np[:, 2] > 0.0
        if not valid.any():
            return np.zeros((0, 3), dtype=np.float64)

        fwd = obs_np[valid, 0]
        lat = obs_np[valid, 1]
        cats = obs_np[valid, 3]

        p = self.positions[widx].detach()
        if p.is_cuda:
            torch.cuda.synchronize()
            p = p.cpu()
        pv = p.numpy().reshape(-1)
        px, py = float(pv[0]), float(pv[1])

        h = self.headings[widx, 0].detach()
        if h.is_cuda:
            torch.cuda.synchronize()
            h = h.cpu()
        angle = float(h.numpy().reshape(-1)[0])

        # fx=(cos,sin), lx=(-sin,cos)  →  world = pos + fwd*(cos,sin) + lat*(-sin,cos)
        c, s = math.cos(angle), math.sin(angle)
        world_x = px + fwd * c - lat * s
        world_y = py + fwd * s + lat * c
        return np.stack([world_x, world_y, cats], axis=1).astype(np.float64)

    def render_frame(
        self,
        world: int = 0,
        width: int = 640,
        height: int = 640,
    ) -> "Any":  # np.ndarray (H, W, 3) uint8 RGB
        """Render *world* offscreen and return a ``(H, W, 3)`` uint8 RGB array.

        No display window is required; uses matplotlib's Agg backend internally.
        A :class:`~rendering.FrameRenderer` is created lazily and cached per
        ``(world, width, height)`` key so the track geometry is only set up once.

        Parameters
        ----------
        world
            Which parallel world to snapshot (wraps modulo ``num_worlds``).
        width, height
            Output image size in pixels for the main map view. The returned frame
            may be wider than ``width`` because the renderer allocates a dedicated
            right-side ego panel (no overlay on the map).
        """
        try:
            from . import rendering
        except ImportError:
            import rendering

        widx = int(world) % max(1, int(self.num_worlds))
        key = (widx, width, height)
        if key not in self._frame_renderers:
            n = rendering.count_tracks(self.tracks_dir)
            if n == 0:
                raise RuntimeError(f"No track_* folders under {self.tracks_dir!r}")
            path = rendering.track_json_for_world(self.tracks_dir, widx, n)
            track = rendering.load_track_arrays(path)
            xmin, xmax, ymin, ymax = rendering.bounds_from_track(track)
            self._frame_renderers[key] = rendering.FrameRenderer(
                track=track,
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                width=width,
                height=height,
                target_laps=self.target_laps,
            )

        renderer = self._frame_renderers[key]

        p = self.positions[widx].detach()
        if p.is_cuda:
            torch.cuda.synchronize()
            p = p.cpu()
        pv = p.numpy().reshape(-1)
        pos_xy = (float(pv[0]), float(pv[1]))

        h = self.headings[widx, 0].detach()
        if h.is_cuda:
            torch.cuda.synchronize()
            h = h.cpu()
        heading = float(h.numpy().reshape(-1)[0])

        observed_cones = self._observed_cones(widx)

        a = self.actions[widx].detach()
        if a.is_cuda:
            torch.cuda.synchronize()
            a = a.cpu()
        av = a.numpy().reshape(-1)
        action_steer = float(av[0])
        action_accel = float(av[1])

        eo = self.ego_obs[widx].detach()
        if eo.is_cuda:
            torch.cuda.synchronize()
            eo = eo.cpu()
        ev = eo.numpy().reshape(-1)
        speed_mps = float(ev[0])
        longitudinal_accel_mps2 = float(ev[1])
        yaw_rate_rad_s = float(ev[3])

        lap = int(self._lap_count(widx))

        return renderer.render_frame(
            pos_xy,
            heading,
            observed_cones=observed_cones,
            action_steer=action_steer,
            action_accel=action_accel,
            speed_mps=speed_mps,
            longitudinal_accel_mps2=longitudinal_accel_mps2,
            yaw_rate_rad_s=yaw_rate_rad_s,
            lap=lap,
            target_laps=self.target_laps,
        )

    def start_render(
        self,
        world: int = 0,
        *,
        backend: str = "pygame",
        fps: float = 30.0,
        width: int = 880,
        height: int = 880,
        margin: int = 24,
        window_title: str | None = None,
    ) -> None:
        """Show a live top-down view for **one** parallel world (no multi-view).

        If ``num_worlds > 1``, the simulator still steps every environment; this
        only displays **one** of them. The render thread reads **only** that
        world's position and heading—other worlds are not sampled for drawing.

        Drawing runs on a separate daemon thread at ``fps``; ``step()`` stays
        on the hot path. Only the render thread pulls that world's state to CPU
        (and syncs the GPU) at display rate.

        Parameters
        ----------
        world
            Index of the single world to show (``world % num_worlds``). Uses the
            same track file as the sim for that index
            (``world % num_track_folders`` under ``tracks_dir``).
        backend
            ``\"pygame\"`` (default, fastest) or ``\"matplotlib\"`` (closer to
            the dashed centerline style in ``track.py``'s jpeg export, usually slower).
        fps
            Cap for redraws per second.
        width, height
            Window size in pixels.
        margin
            Screen margin in pixels (pygame backend).
        window_title
            Optional window title.
        """
        try:
            from . import rendering
        except ImportError:
            import rendering

        self.stop_render()
        n = rendering.count_tracks(self.tracks_dir)
        if n == 0:
            raise RuntimeError(f"No track_* folders under {self.tracks_dir!r}")
        widx = int(world) % max(1, int(self.num_worlds))
        path = rendering.track_json_for_world(self.tracks_dir, widx, n)
        track = rendering.load_track_arrays(path)
        xmin, xmax, ymin, ymax = rendering.bounds_from_track(track)

        def position_xy() -> tuple[float, float]:
            # Render thread: force host copy (GPU / cross-thread safe).
            p = self.positions[widx].detach()
            if p.is_cuda:
                torch.cuda.synchronize()
                p = p.cpu()
            v = p.numpy().reshape(-1)
            return (float(v[0]), float(v[1]))

        def heading_rad() -> float:
            h = self.headings[widx, 0].detach()
            if h.is_cuda:
                torch.cuda.synchronize()
                h = h.cpu()
            return float(h.numpy().reshape(-1)[0])

        def obs_cones():
            return self._observed_cones(widx)

        def lap_count() -> int:
            return self._lap_count(widx)

        title = window_title or f"fsae-gputracks — world {widx}"

        self._render_handle = rendering.make_renderer(
            backend,
            positions_accessor=position_xy,
            heading_accessor=heading_rad,
            obs_cones_accessor=obs_cones,
            lap_accessor=lap_count,
            target_laps=self.target_laps,
            track=track,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            width=width,
            height=height,
            margin=margin,
            fps=fps,
            title=title,
        )
        self._render_handle.start()

    def wait_until_render_closed(self, timeout: float | None = None) -> bool:
        """Block until the render window is closed or rendering is stopped.

        Use this after stepping so the window stays open (the sim loop may finish
        in milliseconds while the view keeps updating at ``fps``).

        Returns True if the window closed or rendering stopped, False on timeout.
        """
        if self._render_handle is None:
            return True
        w = getattr(self._render_handle, "wait_until_closed", None)
        if w is None:
            return True
        return w(timeout)

    def stop_render(self) -> None:
        """Stop the live view if ``start_render`` was used."""
        if self._render_handle is not None:
            self._render_handle.stop()
            self._render_handle = None

    def close(self) -> None:
        """Release the render window and underlying simulator resources."""
        self.stop_render()
        for fr in self._frame_renderers.values():
            fr.close()
        self._frame_renderers.clear()
