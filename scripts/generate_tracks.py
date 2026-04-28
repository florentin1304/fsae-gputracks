"""
Generate N random FSAE tracks in parallel using a multiprocessing pool.

Each track is saved to its own folder under OUTPUT_DIR:
  - track.json   : cones (left/right) and centerline
  - track.jpeg   : visualization of the track

Workers are created once (Pool) and reused across all tasks.
imap_unordered feeds work lazily so Ctrl+C is always responsive.
Each worker retries with fresh seeds until it successfully produces a track.

Usage:
    python generate_tracks.py -n 1000 -o /path/to/output
    python generate_tracks.py --n-tracks 500 --output-dir ./data/tracks
"""

import json
import os
import sys
import shutil
import random
import argparse
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import numpy as np

from random_track_generator.track_generator import _create_track, PRESET_PARAMS
from random_track_generator.track import SimType, Preset

N_WORKERS = os.cpu_count()
ALL_PRESETS = ["small", "medium", "large"]

DEFAULT_OUTPUT  = Path(__file__).parent.parent / "data/tracks"
DEFAULT_N       = 100_000
DEFAULT_WEIGHTS = {"small": 5, "medium": 50, "large": 45}


def generate_one(args: tuple) -> tuple:
    """
    Generate a single track and save it to disk.

    Retries with a fresh seed on every failure so the worker never hangs.
    Returns (index, preset, length_m, n_cones) on success.
    """
    i, seed, preset, tracks_dir = args
    rng    = random.Random(seed)
    params = PRESET_PARAMS[Preset[preset.upper()]]

    while True:
        try:
            track  = _create_track(**params, seed=rng.randint(0, 2**31))
            folder = Path(tracks_dir) / f"track_{i:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            track.save(folder, SimType.TRACK)
            if track.centerline is None:
                continue
            n_cl    = len(track.centerline)
            length  = n_cl * 0.1                           # centerline at 0.1 m steps
            n_cones = len(track.cones_left) + len(track.cones_right)
            return i, preset, length, n_cl, n_cones
        except Exception:
            continue   # draw a new seed and try again


def _array_stats(arr: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(arr)),
        "std":  float(np.std(arr)),
        "min":  float(np.min(arr)),
        "max":  float(np.max(arr)),
        "q10":  float(np.quantile(arr, 0.10)),
        "q25":  float(np.quantile(arr, 0.25)),
        "q50":  float(np.quantile(arr, 0.50)),
        "q75":  float(np.quantile(arr, 0.75)),
        "q90":  float(np.quantile(arr, 0.90)),
    }


def _parse_weights(raw: list[str]) -> dict[str, float]:
    """Parse 'preset=weight' strings into a normalised float dict."""
    weights: dict[str, float] = {}
    for item in raw:
        try:
            name, val = item.split("=")
            weights[name.strip().lower()] = float(val)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid preset weight '{item}'. Expected format: preset=weight (e.g. small=5)"
            )
    unknown = set(weights) - set(ALL_PRESETS)
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown preset(s): {unknown}. Valid: {ALL_PRESETS}")
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def parse_args() -> argparse.Namespace:
    default_weights_str = " ".join(f"{k}={v}" for k, v in DEFAULT_WEIGHTS.items())
    parser = argparse.ArgumentParser(
        description="Generate random FSAE tracks in parallel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-n", "--n-tracks",
        type=int,
        default=DEFAULT_N,
        metavar="N",
        help="Number of tracks to generate.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Directory where track folders will be saved.",
    )
    parser.add_argument(
        "-p", "--presets",
        nargs="+",
        default=[f"{k}={v}" for k, v in DEFAULT_WEIGHTS.items()],
        metavar="PRESET=WEIGHT",
        help=(
            "Preset mix as 'name=weight' pairs. Weights are relative and will be "
            f"normalised to 100%%. Valid presets: {ALL_PRESETS}. "
            f"Default: {default_weights_str}"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    n_tracks: int    = args.n_tracks
    weights: dict[str, float] = _parse_weights(args.presets)

    if output_dir.exists():
        print(f"Clearing existing tracks in {output_dir} …")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    # Build preset list with exact counts derived from weights, distributing
    # any rounding remainder to the largest-weight preset.
    counts  = {k: int(n_tracks * w) for k, w in weights.items()}
    deficit = n_tracks - sum(counts.values())
    largest = max(weights, key=lambda k: weights[k])
    counts[largest] += deficit

    preset_list: list[str] = []
    for preset, count in counts.items():
        preset_list.extend([preset] * count)
    random.shuffle(preset_list)

    print("Preset mix: " + ", ".join(f"{k}: {counts[k]} ({weights[k]*100:.1f}%)" for k in weights))

    tasks = [
        (i, random.randint(0, 2**31), preset_list[i], str(output_dir))
        for i in range(n_tracks)
    ]

    records: list[dict] = []
    pool = Pool(processes=N_WORKERS)
    try:
        with tqdm(total=n_tracks, desc="Generating tracks", unit="track") as pbar:
            for idx, preset, length, n_cl, n_cones in pool.imap_unordered(generate_one, tasks, chunksize=1):
                records.append({"preset": preset, "length": length, "n_cl": n_cl, "n_cones": n_cones})
                pbar.update(1)
        pool.close()
        pool.join()
    except KeyboardInterrupt:
        print("\nInterrupted — terminating workers…")
        pool.terminate()
        pool.join()

    # Build and save stats
    print(f"Done generating tracks ({len(records)} tracks)... ")
    print("Computing statistics...")
    preset_dist = {}
    for r in records:
        preset_dist[r["preset"]] = preset_dist.get(r["preset"], 0) + 1

    stats = {
        "n_tracks": len(records),
        "preset_distribution": preset_dist,
        "length_m":   _array_stats(np.array([r["length"]  for r in records])),
        "length_pts": _array_stats(np.array([r["n_cl"]    for r in records])),
        "n_cones":    _array_stats(np.array([r["n_cones"] for r in records])),
    }
    stats_path = output_dir / "track_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Done computing statistics — {len(records)} tracks saved to {output_dir}")
    print(f"Statistics saved to {stats_path}")


if __name__ == "__main__":
    main()
