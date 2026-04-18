#!/usr/bin/env python3
"""
Drive with constant controls: zero steering, fixed throttle — mostly straight-line motion.

The bicycle model clears actions after each step, so we rewrite the same command every
``step()`` (see ``src/sim/kinematics/bicycle_model.hpp``).

Usage (from repo root, after building):

    python scripts/run_straight_demo.py --render --steps 600

With ``--render``, the sim is **paced** (~one step per video frame) so you can see the car move.
Use ``--turbo`` for maximum step rate (physics only finishes in the GUI after all steps — looks frozen).

The script prepends the repo ``build/`` and ``src/`` directories to ``sys.path``.
"""

from __future__ import annotations

import argparse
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

    from env import RacingEnv

    p = argparse.ArgumentParser(description="Straight-line demo for visualization.")
    p.add_argument("--steps", type=int, default=3000, help="Simulation steps to run.")
    p.add_argument(
        "--throttle",
        type=float,
        default=0.35,
        help="Normalized acceleration in [0, 1] (action column 1).",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="Open live view (pygame). Requires pygame and a display.",
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="With --render, exit as soon as the sim loop finishes (window closes immediately).",
    )
    p.add_argument(
        "--turbo",
        action="store_true",
        help="Run physics as fast as possible (no sleep). With --render the car will look frozen "
        "because the sim finishes before the window can show motion; default is realtime pacing.",
    )
    p.add_argument("--fps", type=float, default=30.0, help="Render framerate cap.")
    p.add_argument(
        "--tracks-dir",
        type=Path,
        default=None,
        help="Track directory with track_XXXXXX folders (default: <repo>/data/tracks).",
    )
    args = p.parse_args()

    throttle = max(0.0, min(1.0, float(args.throttle)))
    tracks_dir = (
        str(args.tracks_dir.resolve())
        if args.tracks_dir is not None
        else str(repo / "data" / "tracks")
    )

    env = RacingEnv(num_worlds=1, tracks_dir=tracks_dir)

    if args.render:
        env.start_render(world=0, backend="pygame", fps=args.fps)

    act = env.actions
    # Without pacing, thousands of steps finish in milliseconds while pygame draws ~30 FPS — you
    # only see the final pose. When --render and not --turbo, sleep ~one frame per step so motion
    # is visible (wall time ≈ steps / fps).
    pace = bool(args.render and not args.turbo)
    step_delay = (1.0 / max(1.0, float(args.fps))) if pace else 0.0

    try:
        for _ in range(args.steps):
            # [W, 2]: steering, acceleration — must be set each step.
            act[:, 0] = 0.0
            act[:, 1] = throttle
            env.step()
            if step_delay > 0.0:
                time.sleep(step_delay)
        if args.render and not args.no_wait:
            # Keep the window open after physics finishes (step() is much faster than realtime).
            env.wait_until_render_closed()
    finally:
        env.close()


if __name__ == "__main__":
    main()
