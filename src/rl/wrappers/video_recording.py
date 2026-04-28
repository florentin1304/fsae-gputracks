"""Periodic video recording wrapper for the Madrona racing simulator."""

from __future__ import annotations

import glob
import os
import threading

__all__ = ["VideoRecordingWrapper"]


class VideoRecordingWrapper:
    """Env wrapper that periodically records MP4 clips and maintains a merged video.

    Wraps a :class:`~rl.RacingSkrlTorchWrapper` transparently — all attributes
    and methods not overridden here are delegated to the inner env, so SKRL's
    ``SequentialTrainer`` receives the same interface it expects.

    Directory layout::

        {run_dir}/
            videos/step_XXXXXXXX.mp4   ← individual clips
            merged_video.mp4           ← concatenation of all clips so far

    ``record_every`` counts calls to :meth:`step`.  With ``num_envs`` parallel
    worlds, each call advances all worlds simultaneously.

    Parameters
    ----------
    env
        A :class:`~rl.RacingSkrlTorchWrapper` (or any compatible SKRL env).
    run_dir
        Root log directory for this run (e.g. ``data/logs/my_run``).
    record_every
        Number of :meth:`step` calls between clip triggers.
    record_length
        Frames to capture per clip.
    fps
        Frame-rate for saved MP4 files.
    world
        Which parallel world to snapshot (default 0).
    width, height
        Output frame dimensions in pixels.
    """

    def __init__(
        self,
        env,
        run_dir: str,
        record_every: int = 500,
        record_length: int = 100,
        fps: int = 15,
        world: int = 0,
        width: int = 640,
        height: int = 640,
    ) -> None:
        try:
            import imageio  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "imageio is required for video recording. "
                "Install it with: pip install 'imageio[ffmpeg]'"
            ) from exc

        self._env = env
        self._clips_dir = os.path.join(run_dir, "videos")
        self._merged_path = os.path.join(run_dir, "merged_video.mp4")
        self._record_every = record_every
        self._record_length = record_length
        self._fps = fps
        self._world = world
        self._width = width
        self._height = height
        self._frames: list = []
        self._recording = False
        self._total_steps: int = 0

        # Merge runs on a background thread so it never blocks training.
        # _merge_pending ensures that if a new clip arrives while a merge is
        # already in flight, the merge loop runs once more after finishing
        # (picking up the new clip) rather than being silently dropped.
        self._merge_lock = threading.Lock()
        self._merge_thread: threading.Thread | None = None
        self._merge_pending: bool = False

        os.makedirs(self._clips_dir, exist_ok=True)

    # --- SKRL-facing interface ------------------------------------------------

    def step(self, actions):
        result = self._env.step(actions)
        self._total_steps += 1

        if not self._recording and self._total_steps % self._record_every == 0:
            self._recording = True
            self._frames = []
            print(
                f"[VideoRecorder] Starting clip at step {self._total_steps} "
                f"({self._record_length} frames @ {self._fps} fps)"
            )

        if self._recording:
            self._frames.append(
                self._env._env.render_frame(
                    world=self._world, width=self._width, height=self._height
                )
            )
            if len(self._frames) >= self._record_length:
                self._save_clip()
                self._recording = False

        return result

    def reset(self):
        return self._env.reset()

    def state(self):
        return self._env.state()

    def render(self, *args, **kwargs):
        return self._env.render(*args, **kwargs)

    def close(self):
        return self._env.close()

    def __getattr__(self, name):
        # Delegate everything else (observation_space, action_space, state_space,
        # num_envs, device, …) straight to the wrapped SKRL env.
        return getattr(self._env, name)

    # --- internal helpers -----------------------------------------------------

    def _save_clip(self) -> None:
        import imageio

        clip_path = os.path.join(self._clips_dir, f"step_{self._total_steps:08d}.mp4")
        imageio.mimwrite(clip_path, self._frames, fps=self._fps, codec="libx264")
        print(f"[VideoRecorder] Saved {len(self._frames)}-frame clip → {clip_path}")
        self._frames = []
        self._trigger_merge()

    def _trigger_merge(self) -> None:
        """Schedule a merged-video rebuild on the background thread.

        If a merge is already running, sets ``_merge_pending`` so the thread
        loops once more after finishing (guaranteeing the latest clip is always
        included) without ever running two merges concurrently.
        """
        with self._merge_lock:
            if self._merge_thread is not None and self._merge_thread.is_alive():
                self._merge_pending = True
                return
            self._merge_pending = False
            self._merge_thread = threading.Thread(
                target=self._merge_loop, daemon=True, name="MergeVideo"
            )
            self._merge_thread.start()

    def _merge_loop(self) -> None:
        """Run ``_update_merged`` and repeat if a new clip arrived mid-run."""
        while True:
            self._update_merged()
            with self._merge_lock:
                if not self._merge_pending:
                    break
                self._merge_pending = False

    def _update_merged(self) -> None:
        import imageio

        clip_files = sorted(glob.glob(os.path.join(self._clips_dir, "step_*.mp4")))
        if not clip_files:
            return

        all_frames: list = []
        for path in clip_files:
            with imageio.get_reader(path) as reader:
                for frame in reader:
                    all_frames.append(frame)

        imageio.mimwrite(self._merged_path, all_frames, fps=self._fps, codec="libx264")
        print(
            f"[VideoRecorder] Merged video updated "
            f"({len(clip_files)} clips, {len(all_frames)} frames) → {self._merged_path}"
        )
