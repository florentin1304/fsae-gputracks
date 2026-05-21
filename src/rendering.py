"""Real-time track visualization for a **single** environment (one world index).

The window shows one track layout and one ego pose. It does not batch-draw
multiple parallel worlds—callers pass accessors for exactly one world.

Uses the same palette as ``random_track_generator/track.py`` (TRACK jpeg export):
dark navy background, blue / yellow cones, white centerline, orange ego (matplotlib
backend uses a dashed centerline like that jpeg; pygame uses a thin solid line for speed).

Rendering runs on a daemon thread at a capped framerate so ``step()`` stays fast.
The render thread is the only place that pulls GPU tensors to CPU (at display rate),
and only for the tensors that accessors read (typically one position + heading).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import numpy as np

# --- Visual theme (match track.py save jpeg) --------------------------------
_BG = "#0b1b2b"
_CONE_LEFT = "#2f80ed"
_CONE_RIGHT = "#f2c94c"
_CONE_ORANGE = "#e67e22"
_CONE_UNKNOWN = "#6a7a8a"
_CENTERLINE = "#ffffff"
_CHECKPOINT_MID = "#eb5757"
_CHECKPOINT_START = "#27ae60"
_EGO = "#f2994a"
_EGO_HEAD_LEN = 3.0  # meters, same arrow length as track.py preview

# Cone observation categories (mirrors C++ ConeObsCategory / rl.cone_category).
CONE_CATEGORY_UNKNOWN = 0
CONE_CATEGORY_LEFT = 1
CONE_CATEGORY_RIGHT = 2
CONE_CATEGORY_ORANGE = 3


def cone_color_from_category(cat: float) -> str:
    """Map category int to matplotlib/pygame hex color."""
    c = int(round(float(cat)))
    if c == CONE_CATEGORY_ORANGE:
        return _CONE_ORANGE
    if c == CONE_CATEGORY_LEFT:
        return _CONE_LEFT
    if c == CONE_CATEGORY_RIGHT:
        return _CONE_RIGHT
    return _CONE_UNKNOWN


def _scatter_track_cones_ax(ax: Any, track: dict[str, np.ndarray], *, s: int = 8, zorder: int = 2) -> None:
    """Draw track cones: first two per side orange, remainder blue/yellow."""
    if "cones_left" in track:
        cl = track["cones_left"]
        if len(cl) > 2:
            ax.scatter(cl[2:, 0], cl[2:, 1], s=s, c=_CONE_LEFT, zorder=zorder)
        n = min(2, len(cl))
        if n > 0:
            ax.scatter(cl[:n, 0], cl[:n, 1], s=s, c=_CONE_ORANGE, zorder=zorder + 1)
    if "cones_right" in track:
        cr = track["cones_right"]
        if len(cr) > 2:
            ax.scatter(cr[2:, 0], cr[2:, 1], s=s, c=_CONE_RIGHT, zorder=zorder)
        n = min(2, len(cr))
        if n > 0:
            ax.scatter(cr[:n, 0], cr[:n, 1], s=s, c=_CONE_ORANGE, zorder=zorder + 1)


def _observed_cones_xy_categories(cones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Nx2 or Nx3 observed-cone array into xy and per-cone category."""
    if cones.ndim != 2 or cones.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if cones.shape[1] >= 3:
        return cones[:, :2].astype(np.float64), cones[:, 2].astype(np.float64)
    return cones[:, :2].astype(np.float64), np.zeros(cones.shape[0], dtype=np.float64)


# --- Ego footprint (meters) --------------------------------------------------
# The simulator state is referenced at the rear axle (see kinematic bicycle model).
# Use an approximate FSAE-sized footprint for visualization.
_EGO_LENGTH_M = 2.80  # bumper-to-bumper
_EGO_WIDTH_M = 1.50
_EGO_REAR_OVERHANG_M = 0.55  # rear-axle to rear bumper

# --- Ego inset (bottom-right picture-in-picture) --------------------------------
_BG_RGB = (0x0B, 0x1B, 0x2B)         # matches _BG hex
_INSET_ZOOM_M = 20.0                  # half-width (meters) of world shown in the inset
_INSET_SIZE_FRAC = 0.28               # inset side = this fraction of min(frame_w, frame_h)
_INSET_PADDING = 12                   # pixels between inset edge and frame edge
_INSET_BORDER_COLOR = (180, 180, 180) # light-grey border around inset
_INSET_BORDER_W = 2                   # border thickness (pixels)
_INSET_CONE_SQ_HALF = 7              # half-side of cone highlight square in inset pixels
_INSET_CONE_SQ_THICK = 2             # cone highlight border thickness (pixels)

# FrameRenderer: allocate a dedicated right-side ego panel (no overlap with map).
_EGO_PANEL_WIDTH_FRAC_OF_H = 0.42  # panel_width = this * output_height

# --- Bicycle model constants (mirror src/sim/kinematics/bicycle_model.hpp) ---
_SIM_DT_S = 0.05
_MAX_ACCEL_MPS2 = 5.0
_MAX_STEER_RAD = 0.52
_WHEELBASE_M = 1.53
_FRICTION_MU = 3.0
_GRAVITY = 9.81
_DOWNFORCE_COEFF = 0.0
_STEER_LIMIT_K = 0.003
_MAX_SPEED_MPS = 30.0
_TRACTION_AMAX_MPS2 = _FRICTION_MU * _GRAVITY
_SPEED_HISTORY_SEC = 5.0
_SPEED_HISTORY_MAXLEN = max(1, int(round(_SPEED_HISTORY_SEC / _SIM_DT_S)))


def _ego_rect_world(
    x: float,
    y: float,
    theta: float,
    *,
    length_m: float = _EGO_LENGTH_M,
    width_m: float = _EGO_WIDTH_M,
    rear_overhang_m: float = _EGO_REAR_OVERHANG_M,
) -> np.ndarray:
    """Return 4x2 world corners of the ego rectangle (rear-axle referenced).

    Corner order is clockwise starting from front-left (for drawing a polygon).
    """
    # Rear axle reference point; rectangle center is shifted forward by:
    #   center_offset = (length/2 - rear_overhang)
    center_offset = 0.5 * length_m - rear_overhang_m
    c, s = math.cos(theta), math.sin(theta)
    cx = x + center_offset * c
    cy = y + center_offset * s

    hx, hy = 0.5 * length_m * c, 0.5 * length_m * s           # forward half-length
    wx, wy = 0.5 * width_m * -s, 0.5 * width_m * c            # left half-width (90° CCW)

    # front-left, front-right, rear-right, rear-left
    return np.array(
        [
            [cx + hx + wx, cy + hy + wy],
            [cx + hx - wx, cy + hy - wy],
            [cx - hx - wx, cy - hy - wy],
            [cx - hx + wx, cy - hy + wy],
        ],
        dtype=np.float64,
    )


def _draw_hollow_square(
    img: np.ndarray,
    cx: int,
    cy: int,
    half: int,
    color: tuple,
    thickness: int = 2,
) -> None:
    """Draw a hollow square border in-place on a (H, W, 3) uint8 numpy image."""
    h, w = img.shape[:2]
    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)
    t = thickness
    img[y0 : min(h, y0 + t), x0:x1] = color           # top edge
    img[max(0, y1 - t) : y1, x0:x1] = color           # bottom edge
    img[y0:y1, x0 : min(w, x0 + t)] = color           # left edge
    img[y0:y1, max(0, x1 - t) : x1] = color           # right edge


def count_tracks(tracks_dir: str) -> int:
    n = 0
    try:
        for name in os.listdir(tracks_dir):
            if name.startswith("track_") and os.path.isdir(
                os.path.join(tracks_dir, name)
            ):
                n += 1
    except OSError:
        pass
    return n


def track_json_for_world(tracks_dir: str, world_idx: int, num_tracks: int) -> str:
    if num_tracks <= 0:
        raise ValueError("No track_* folders in tracks_dir")
    idx = world_idx % num_tracks
    return os.path.join(tracks_dir, f"track_{idx:06d}", "track.json")


def load_track_arrays(path: str) -> dict[str, np.ndarray]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out: dict[str, np.ndarray] = {}
    for key in (
        "cones_left",
        "cones_right",
        "centerline",
        "boundary_left",
        "boundary_right",
    ):
        v = data.get(key)
        if v is not None:
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                out[key] = arr[:, :2]
    return out


def checkpoint_mid_from_centerline(centerline: np.ndarray) -> tuple[float, float]:
    """World position of the mid-track checkpoint (~50% arc from start)."""
    cl = np.asarray(centerline, dtype=np.float64)
    if cl.ndim != 2 or cl.shape[0] < 2:
        return (float(cl[0, 0]), float(cl[0, 1])) if len(cl) else (0.0, 0.0)

    n = cl.shape[0]
    seg_lens = np.hypot(np.diff(cl[:, 0], append=cl[0:1, 0]), np.diff(cl[:, 1], append=cl[0:1, 1]))
    lap_len = float(np.sum(seg_lens))
    if lap_len < 1e-6:
        mid_i = n // 2
        return (float(cl[mid_i, 0]), float(cl[mid_i, 1]))

    half = 0.5 * lap_len
    acc = 0.0
    for i in range(n):
        acc += float(seg_lens[i])
        if acc >= half:
            j = (i + 1) % n
            return (float(cl[j, 0]), float(cl[j, 1]))
    mid_i = n // 2
    return (float(cl[mid_i, 0]), float(cl[mid_i, 1]))


def bounds_from_track(track: dict[str, np.ndarray], pad: float = 5.0) -> tuple[float, float, float, float]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k in ("cones_left", "cones_right", "centerline"):
        if k in track:
            xs.append(track[k][:, 0])
            ys.append(track[k][:, 1])
    if not xs:
        return -pad, pad, -pad, pad
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    xmin, xmax = float(x_all.min()), float(x_all.max())
    ymin, ymax = float(y_all.min()), float(y_all.max())
    return xmin - pad, xmax + pad, ymin - pad, ymax + pad


def _world_to_screen(
    xy: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    w: int,
    h: int,
    margin: int,
) -> np.ndarray:
    """Map Nx2 world (x right, y up) to Nx2 integer screen coords (y down)."""
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    rw = w - 2 * margin
    rh = h - 2 * margin
    x = xy[:, 0]
    y = xy[:, 1]
    sx = margin + (x - xmin) / (xmax - xmin) * rw
    sy = margin + (ymax - y) / (ymax - ymin) * rh
    return np.stack([sx, sy], axis=1).astype(np.int32)


def _lap_hud_text(lap: int, target_laps: int) -> str:
    return f"Lap: {lap} / {target_laps}"


def _draw_checkpoint_pygame(
    surf: Any,
    xy: np.ndarray,
    *,
    color: tuple[int, int, int],
    size: int,
) -> None:
    import pygame

    if len(xy) < 1:
        return
    cx, cy = int(xy[0, 0]), int(xy[0, 1])
    half = max(4, size)
    pygame.draw.line(surf, color, (cx - half, cy - half), (cx + half, cy + half), 2)
    pygame.draw.line(surf, color, (cx - half, cy + half), (cx + half, cy - half), 2)
    pygame.draw.circle(surf, color, (cx, cy), half, 1)


def _draw_centerline_pygame(surf: Any, color: tuple[int, int, int], points: np.ndarray, width: int = 1) -> None:
    """Stroke centerline (solid; pygame has no built-in dashes; mpl backend uses '--')."""
    import pygame

    if len(points) < 2:
        return
    pairs = [(int(points[i, 0]), int(points[i, 1])) for i in range(len(points))]
    pygame.draw.lines(surf, color, False, pairs, width)


class RealtimeTrackRenderer:
    """Pygame window on a background thread (one track + one ego pose)."""

    def __init__(
        self,
        *,
        positions_accessor: Callable[[], tuple[float, float]],
        heading_accessor: Callable[[], float],
        obs_cones_accessor: "Callable[[], np.ndarray] | None" = None,
        lap_accessor: "Callable[[], int] | None" = None,
        target_laps: int = 2,
        track: dict[str, np.ndarray],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        width: int,
        height: int,
        margin: int,
        fps: float,
        title: str,
    ) -> None:
        self._pos = positions_accessor
        self._heading = heading_accessor
        self._obs_cones = obs_cones_accessor
        self._lap = lap_accessor
        self._target_laps = max(1, int(target_laps))
        self._xmin = xmin
        self._xmax = xmax
        self._ymin = ymin
        self._ymax = ymax
        self._w = width
        self._h = height
        self._margin = margin
        self._fps = max(1.0, float(fps))
        self._title = title

        self._cone_l = _world_to_screen(
            track["cones_left"], xmin, xmax, ymin, ymax, width, height, margin
        )
        self._cone_r = _world_to_screen(
            track["cones_right"], xmin, xmax, ymin, ymax, width, height, margin
        )
        if "centerline" in track:
            cl = track["centerline"]
            if len(cl) > 4000:
                cl = cl[:: max(1, len(cl) // 4000)]
            self._center_scr = _world_to_screen(
                cl, xmin, xmax, ymin, ymax, width, height, margin
            )
        else:
            self._center_scr = np.zeros((0, 2), dtype=np.int32)

        if "centerline" in track and len(track["centerline"]) >= 2:
            mx, my = checkpoint_mid_from_centerline(track["centerline"])
            sx, sy = float(track["centerline"][0, 0]), float(track["centerline"][0, 1])
            self._mid_scr = _world_to_screen(
                np.array([[mx, my]], dtype=np.float64),
                xmin, xmax, ymin, ymax, width, height, margin,
            )
            self._start_scr = _world_to_screen(
                np.array([[sx, sy]], dtype=np.float64),
                xmin, xmax, ymin, ymax, width, height, margin,
            )
        else:
            self._mid_scr = np.zeros((0, 2), dtype=np.int32)
            self._start_scr = np.zeros((0, 2), dtype=np.int32)

        self._stop = threading.Event()
        self._window_closed = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._window_closed.clear()
        self._thread = threading.Thread(target=self._loop, name="TrackRender", daemon=True)
        self._thread.start()

    def wait_until_closed(self, timeout: float | None = None) -> bool:
        """Block until the user closes the window or :meth:`stop` is called.

        Returns True if the window was closed or rendering stopped, False on timeout.
        """
        return self._window_closed.wait(timeout)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._window_closed.set()

    def _loop(self) -> None:
        import pygame

        pygame.init()
        pygame.display.set_caption(self._title)
        screen = pygame.display.set_mode((self._w, self._h))
        clock = pygame.time.Clock()
        bg = pygame.Color(_BG)
        c_left = pygame.Color(_CONE_LEFT)
        c_right = pygame.Color(_CONE_RIGHT)
        c_orange = pygame.Color(_CONE_ORANGE)
        c_line = (255, 255, 255)
        c_mid = pygame.Color(_CHECKPOINT_MID)
        c_start = pygame.Color(_CHECKPOINT_START)
        c_ego = pygame.Color(_EGO)

        cone_radius = max(2, self._w // 200)
        chk_size = max(6, cone_radius * 2)
        font = pygame.font.SysFont(None, max(18, self._w // 28))

        while not self._stop.is_set():
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self._stop.set()
                    break

            screen.fill(bg)

            for i in range(len(self._cone_l)):
                col = c_orange if i < 2 else c_left
                pygame.draw.circle(
                    screen, col, (int(self._cone_l[i, 0]), int(self._cone_l[i, 1])), cone_radius
                )
            for i in range(len(self._cone_r)):
                col = c_orange if i < 2 else c_right
                pygame.draw.circle(
                    screen, col, (int(self._cone_r[i, 0]), int(self._cone_r[i, 1])), cone_radius
                )

            if len(self._center_scr) >= 2:
                _draw_centerline_pygame(screen, c_line, self._center_scr, width=1)

            if len(self._start_scr) > 0:
                _draw_checkpoint_pygame(screen, self._start_scr, color=c_start, size=chk_size)
            if len(self._mid_scr) > 0:
                _draw_checkpoint_pygame(screen, self._mid_scr, color=c_mid, size=chk_size)

            x, y = self._pos()
            theta = self._heading()

            xy = np.array([[x, y]], dtype=np.float64)
            scr = _world_to_screen(
                xy, self._xmin, self._xmax, self._ymin, self._ymax, self._w, self._h, self._margin
            )
            cx, cy = int(scr[0, 0]), int(scr[0, 1])

            # Ego footprint (rotated rectangle) in world space → screen polygon.
            ego_poly_w = _ego_rect_world(x, y, theta)
            ego_poly_s = _world_to_screen(
                ego_poly_w,
                self._xmin,
                self._xmax,
                self._ymin,
                self._ymax,
                self._w,
                self._h,
                self._margin,
            )
            pts = [(int(ego_poly_s[i, 0]), int(ego_poly_s[i, 1])) for i in range(len(ego_poly_s))]
            pygame.draw.polygon(screen, c_ego, pts, 0)

            # Heading arrow: line + triangular head, in screen space.
            tip_w = np.array([[x + _EGO_HEAD_LEN * math.cos(theta), y + _EGO_HEAD_LEN * math.sin(theta)]], dtype=np.float64)
            tip_s = _world_to_screen(
                tip_w,
                self._xmin,
                self._xmax,
                self._ymin,
                self._ymax,
                self._w,
                self._h,
                self._margin,
            )
            tx, ty = int(tip_s[0, 0]), int(tip_s[0, 1])
            pygame.draw.line(screen, (255, 255, 255), (cx, cy), (tx, ty), max(2, cone_radius))
            # Arrowhead triangle
            vx, vy = tx - cx, ty - cy
            vlen = math.hypot(vx, vy)
            if vlen > 1e-6:
                ux, uy = vx / vlen, vy / vlen
                # perpendicular
                px, py = -uy, ux
                head_len = max(10, 3 * cone_radius)
                head_w = max(6, 2 * cone_radius)
                bx = tx - int(round(head_len * ux))
                by = ty - int(round(head_len * uy))
                p1 = (tx, ty)
                p2 = (bx + int(round(head_w * px)), by + int(round(head_w * py)))
                p3 = (bx - int(round(head_w * px)), by - int(round(head_w * py)))
                pygame.draw.polygon(screen, (255, 255, 255), [p1, p2, p3], 0)

            if self._obs_cones is not None:
                cones_raw = self._obs_cones()
                if cones_raw is not None and len(cones_raw) > 0:
                    cones_world, cats = _observed_cones_xy_categories(np.asarray(cones_raw))
                    cones_scr = _world_to_screen(
                        cones_world,
                        self._xmin, self._xmax, self._ymin, self._ymax,
                        self._w, self._h, self._margin,
                    )
                    hs = cone_radius + 3  # half-side of the highlight square
                    for i in range(len(cones_scr)):
                        px_c, py_c = int(cones_scr[i, 0]), int(cones_scr[i, 1])
                        pygame.draw.rect(
                            screen,
                            pygame.Color(cone_color_from_category(cats[i])),
                            pygame.Rect(px_c - hs, py_c - hs, 2 * hs, 2 * hs),
                            2,
                        )

            lap = self._lap() if self._lap is not None else 0
            hud = font.render(_lap_hud_text(lap, self._target_laps), True, (255, 255, 255))
            screen.blit(hud, (12, 12))

            pygame.display.flip()
            clock.tick(self._fps)

        self._window_closed.set()
        pygame.quit()


class MplTrackRenderer:
    """Matplotlib window (typically slower); same single-world view as pygame."""

    def __init__(
        self,
        *,
        positions_accessor: Callable[[], tuple[float, float]],
        heading_accessor: Callable[[], float],
        obs_cones_accessor: "Callable[[], np.ndarray] | None" = None,
        lap_accessor: "Callable[[], int] | None" = None,
        target_laps: int = 2,
        track: dict[str, np.ndarray],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        width: int,
        height: int,
        fps: float,
        title: str,
    ) -> None:
        self._pos = positions_accessor
        self._heading = heading_accessor
        self._obs_cones = obs_cones_accessor
        self._lap = lap_accessor
        self._target_laps = max(1, int(target_laps))
        self._track = track
        self._xmin = xmin
        self._xmax = xmax
        self._ymin = ymin
        self._ymax = ymax
        self._figsize = (width / 100.0, height / 100.0)
        self._fps = max(1.0, float(fps))
        self._title = title
        self._stop = threading.Event()
        self._window_closed = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._window_closed.clear()
        self._thread = threading.Thread(target=self._loop, name="MplTrackRender", daemon=True)
        self._thread.start()

    def wait_until_closed(self, timeout: float | None = None) -> bool:
        return self._window_closed.wait(timeout)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._window_closed.set()

    def _loop(self) -> None:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon
        from matplotlib.patches import FancyArrowPatch

        fig, ax = plt.subplots(figsize=self._figsize, dpi=100)

        def _on_close(_evt: Any) -> None:
            self._stop.set()

        fig.canvas.mpl_connect("close_event", _on_close)
        fig.patch.set_facecolor(_BG)
        ax.set_facecolor(_BG)
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(self._title, color="white", fontsize=9)
        tr = self._track
        _scatter_track_cones_ax(ax, tr, s=8, zorder=2)
        if "centerline" in tr:
            ax.plot(
                tr["centerline"][:, 0],
                tr["centerline"][:, 1],
                lw=1.0,
                ls="--",
                c=_CENTERLINE,
                alpha=0.9,
                zorder=1,
            )
            if len(tr["centerline"]) >= 2:
                mx, my = checkpoint_mid_from_centerline(tr["centerline"])
                sx, sy = float(tr["centerline"][0, 0]), float(tr["centerline"][0, 1])
                ax.scatter([sx], [sy], marker="o", s=90, c=_CHECKPOINT_START, zorder=4)
                ax.scatter([mx], [my], marker="X", s=110, c=_CHECKPOINT_MID, zorder=4)
        ax.set_xlim(self._xmin, self._xmax)
        ax.set_ylim(self._ymin, self._ymax)

        lap_hud = ax.text(
            0.02,
            0.98,
            _lap_hud_text(0, self._target_laps),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color="white",
            zorder=10,
        )

        ego_poly = Polygon(_ego_rect_world(0.0, 0.0, 0.0), closed=True, facecolor=_EGO, edgecolor="none", zorder=6)
        ax.add_patch(ego_poly)
        ego_arrow = FancyArrowPatch(
            (0.0, 0.0),
            (_EGO_HEAD_LEN, 0.0),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=2.0,
            color="white",
            zorder=7,
        )
        ax.add_patch(ego_arrow)
        obs_scatter = ax.scatter(
            [], [],
            marker="s",
            s=80,
            facecolors="none",
            edgecolors="white",
            linewidths=1.5,
            zorder=7,
        )

        plt.ion()
        plt.show(block=False)
        dt = 1.0 / self._fps
        while not self._stop.is_set():
            x, y = self._pos()
            th = self._heading()
            ego_poly.set_xy(_ego_rect_world(x, y, th))
            ego_arrow.set_positions(
                (x, y),
                (x + _EGO_HEAD_LEN * math.cos(th), y + _EGO_HEAD_LEN * math.sin(th)),
            )
            if self._obs_cones is not None:
                cones_raw = self._obs_cones()
                if cones_raw is not None and len(cones_raw) > 0:
                    xy, cats = _observed_cones_xy_categories(np.asarray(cones_raw))
                    obs_scatter.set_offsets(xy)
                    obs_scatter.set_edgecolors([cone_color_from_category(c) for c in cats])
                    obs_scatter.set_visible(True)
                else:
                    obs_scatter.set_visible(False)
            lap = self._lap() if self._lap is not None else 0
            lap_hud.set_text(_lap_hud_text(lap, self._target_laps))
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(dt)
        self._window_closed.set()
        plt.close(fig)


def _style_dashboard_axis(ax: Any) -> None:
    """Dark theme for traction / speed subplots (right column)."""
    ax.set_facecolor(_BG)
    for spine in ax.spines.values():
        spine.set_color("#6a7a8a")
        spine.set_linewidth(0.6)
    ax.tick_params(colors="#d0d8e0", labelsize=6, length=2, width=0.5)
    ax.xaxis.label.set_color("#d0d8e0")
    ax.yaxis.label.set_color("#d0d8e0")
    ax.title.set_color("#d0d8e0")


class FrameRenderer:
    """Headless (no display) offscreen renderer for a single world.

    Uses matplotlib's Agg backend directly via ``FigureCanvasAgg`` so it never
    touches the display and is safe to call from the training thread.

    The static track (cones, centerline) is baked into a cached background
    buffer; only the ego sprite is redrawn each call, making successive
    ``render_frame`` calls fast enough for periodic video recording.

    Returns ``(H, W, 3)`` uint8 RGB arrays.
    """

    def __init__(
        self,
        *,
        track: dict[str, np.ndarray],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        width: int = 640,
        height: int = 640,
        target_laps: int = 2,
    ) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Circle
        from matplotlib.patches import Polygon
        from matplotlib.patches import FancyArrowPatch

        self._target_laps = max(1, int(target_laps))
        panel_w = max(1, int(round(height * _EGO_PANEL_WIDTH_FRAC_OF_H)))
        self._map_width = int(width)
        self._panel_width = int(panel_w)
        self._width = int(width + panel_w)
        self._height = int(height)
        self._xmin, self._xmax = xmin, xmax
        self._ymin, self._ymax = ymin, ymax

        dpi = 100
        fig = Figure(figsize=(self._width / dpi, self._height / dpi), dpi=dpi, facecolor=_BG)
        self._canvas = FigureCanvasAgg(fig)
        map_frac = self._map_width / float(self._width)
        panel_frac = 1.0 - map_frac
        inset_x = map_frac + 0.01 * panel_frac
        inset_w = panel_frac - 0.02 * panel_frac

        # Right column layout: 3 stacked panels with visible gaps.
        pad_y = 0.028
        gap_y = 0.020
        h_row = (1.0 - 2.0 * pad_y - 2.0 * gap_y) / 3.0
        y_speed = pad_y
        y_traction = pad_y + h_row + gap_y
        y_ego = pad_y + 2.0 * (h_row + gap_y)

        ax_map = fig.add_axes((0.0, 0.0, map_frac, 1.0))
        ax_map.set_facecolor(_BG)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xlim(xmin, xmax)
        ax_map.set_ylim(ymin, ymax)
        ax_map.axis("off")

        # Top: zoomed ego; middle: traction circle; bottom: speed history.
        ax_ego = fig.add_axes((inset_x, y_ego, inset_w, h_row))
        ax_ego.set_facecolor(_BG)
        ax_ego.set_aspect("equal", adjustable="box")
        ax_ego.axis("off")

        ax_traction = fig.add_axes((inset_x, y_traction, inset_w, h_row))
        _style_dashboard_axis(ax_traction)
        # Non-square limits (lat wider than long): let the axis fill the panel.
        ax_traction.set_aspect("auto", adjustable="box")
        ax_traction.set_title("Traction", fontsize=7, pad=2)

        ax_speed = fig.add_axes((inset_x, y_speed, inset_w, h_row))
        _style_dashboard_axis(ax_speed)
        ax_speed.set_xlim(-_SPEED_HISTORY_SEC, 0.0)
        ax_speed.set_ylim(0.0, _MAX_SPEED_MPS * 3.6 * 1.05)
        ax_speed.set_xlabel("Time (s)", fontsize=6)
        ax_speed.set_ylabel("km/h", fontsize=6)
        ax_speed.set_title("Speed", fontsize=7, pad=2)
        ax_speed.grid(True, alpha=0.2, color="#6a7a8a")

        _scatter_track_cones_ax(ax_map, track, s=8, zorder=2)
        _scatter_track_cones_ax(ax_ego, track, s=10, zorder=2)
        if "centerline" in track:
            cl = track["centerline"]
            ax_map.plot(cl[:, 0], cl[:, 1], lw=1.0, ls="--", c=_CENTERLINE, alpha=0.9, zorder=1)
            ax_ego.plot(cl[:, 0], cl[:, 1], lw=1.0, ls="--", c=_CENTERLINE, alpha=0.65, zorder=1)
            if len(cl) >= 2:
                mx, my = checkpoint_mid_from_centerline(cl)
                sx, sy = float(cl[0, 0]), float(cl[0, 1])
                ax_map.scatter([sx], [sy], marker="o", s=70, c=_CHECKPOINT_START, zorder=4)
                ax_map.scatter([mx], [my], marker="X", s=90, c=_CHECKPOINT_MID, zorder=4)

        self._lap_hud = ax_map.text(
            0.02,
            0.98,
            _lap_hud_text(0, self._target_laps),
            transform=ax_map.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            color="white",
            zorder=10,
        )

        self._ego_poly_map = Polygon(_ego_rect_world(0.0, 0.0, 0.0), closed=True, facecolor=_EGO, edgecolor="none", zorder=6)
        ax_map.add_patch(self._ego_poly_map)
        self._ego_arrow_map = FancyArrowPatch(
            (0.0, 0.0),
            (_EGO_HEAD_LEN, 0.0),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=2.0,
            color="white",
            zorder=7,
        )
        ax_map.add_patch(self._ego_arrow_map)

        self._ego_poly_panel = Polygon(_ego_rect_world(0.0, 0.0, 0.0), closed=True, facecolor=_EGO, edgecolor="none", zorder=6)
        ax_ego.add_patch(self._ego_poly_panel)
        self._ego_arrow_panel = FancyArrowPatch(
            (0.0, 0.0),
            (_EGO_HEAD_LEN, 0.0),
            arrowstyle="-|>",
            mutation_scale=14,
            lw=2.0,
            color="white",
            zorder=7,
        )
        ax_ego.add_patch(self._ego_arrow_panel)

        # White hollow squares highlight the cones currently observed by the policy (panel only).
        self._obs_scatter_panel = ax_ego.scatter(
            [], [],
            marker="s",
            s=80,
            facecolors="none",
            edgecolors="white",
            linewidths=1.5,
            zorder=7,
        )

        # --- Traction circle (lateral vs longitudinal accel, m/s²) ------------
        # The sim's true grip limit is μg, but the commanded / achieved accelerations
        # are often well below that (e.g. capped by maxAccel). Use a tighter default
        # view so ±10 m/s² is readable, while still reporting μg.
        # Static grip circle (mu * g at v=0). Per-frame g_eff(v) is applied when
        # clamping the dots, but we keep the drawn circle constant for stability.
        r_grip = float(_TRACTION_AMAX_MPS2)
        lat_view = 30.0
        long_view = 10.0
        ax_traction.set_xlim(-lat_view, lat_view)
        ax_traction.set_ylim(-long_view, long_view)
        ax_traction.axhline(0.0, color="#6a7a8a", lw=0.7, ls="--", alpha=0.85, zorder=1)
        ax_traction.axvline(0.0, color="#6a7a8a", lw=0.7, ls="--", alpha=0.85, zorder=1)
        grip_circle = Circle(
            (0.0, 0.0),
            r_grip,
            fill=False,
            ec="#8899aa",
            ls="--",
            lw=1.0,
            zorder=2,
            label="grip limit",
        )
        ax_traction.add_patch(grip_circle)
        ax_traction.text(0.0, long_view * 0.92, "Accel", ha="center", va="top", fontsize=6, color="#d0d8e0", zorder=3)
        ax_traction.text(0.0, -long_view * 0.92, "Brake", ha="center", va="bottom", fontsize=6, color="#d0d8e0", zorder=3)
        ax_traction.text(-lat_view * 0.92, 0.0, "Left", ha="left", va="center", fontsize=6, color="#d0d8e0", zorder=3)
        ax_traction.text(lat_view * 0.92, 0.0, "Right", ha="right", va="center", fontsize=6, color="#d0d8e0", zorder=3)
        ax_traction.text(
            0.02,
            0.02,
            f"μg={r_grip:.1f} m/s²",
            transform=ax_traction.transAxes,
            ha="left",
            va="bottom",
            fontsize=5,
            color="#d0d8e0",
            alpha=0.85,
            zorder=4,
        )
        ax_traction.set_xlabel("Lat. (m/s²)", fontsize=6)
        ax_traction.set_ylabel("Long. (m/s²)", fontsize=6)

        (self._dot_setpoint,) = ax_traction.plot(
            [], [], "o", ms=5, color=_EGO, zorder=5, label="setpoint"
        )
        (self._dot_actual,) = ax_traction.plot(
            [], [], "o", ms=5, color="white", zorder=6, label="actual"
        )
        ax_traction.legend(
            fontsize=5,
            loc="upper right",
            framealpha=0.35,
            facecolor=_BG,
            edgecolor="#6a7a8a",
            labelcolor="#d0d8e0",
        )

        (self._speed_line,) = ax_speed.plot([], [], color=_CONE_RIGHT, lw=1.4, zorder=3)

        self._speed_hist: deque[float] = deque(maxlen=_SPEED_HISTORY_MAXLEN)

        self._ax_map = ax_map
        self._ax_ego = ax_ego
        self._ax_traction = ax_traction
        self._ax_speed = ax_speed
        self._fig = fig

    def render_frame(
        self,
        pos_xy: tuple[float, float],
        heading_rad: float,
        observed_cones: "np.ndarray | None" = None,
        *,
        action_steer: float | None = None,
        action_accel: float | None = None,
        speed_mps: float | None = None,
        longitudinal_accel_mps2: float | None = None,
        yaw_rate_rad_s: float | None = None,
        lap: int = 0,
        target_laps: int | None = None,
    ) -> np.ndarray:
        """Draw ego and optionally highlight observed cones; return (H, W, 3) uint8 RGB.

        Parameters
        ----------
        observed_cones
            Nx3 float64 array of world-frame (x, y, category) for cones currently
            visible to the policy (Nx2 xy-only accepted).  Pass ``None`` or empty to hide.
        action_steer, action_accel
            Policy commands in ``[-1, 1]`` (steering, longitudinal), same order as
            the simulator action tensor.
        speed_mps, longitudinal_accel_mps2, yaw_rate_rad_s
            Post-step ego telemetry (matches ``ego_observation`` tensor layout).
        """
        x, y = pos_xy
        th = heading_rad

        tgt = self._target_laps if target_laps is None else max(1, int(target_laps))
        self._lap_hud.set_text(_lap_hud_text(int(lap), tgt))

        poly = _ego_rect_world(x, y, th)
        tip = (x + _EGO_HEAD_LEN * math.cos(th), y + _EGO_HEAD_LEN * math.sin(th))

        self._ego_poly_map.set_xy(poly)
        self._ego_arrow_map.set_positions((x, y), tip)

        self._ego_poly_panel.set_xy(poly)
        self._ego_arrow_panel.set_positions((x, y), tip)

        # High-res ego panel: always centered on the ego, no crop/upscale.
        z = float(_INSET_ZOOM_M)
        self._ax_ego.set_xlim(x - z, x + z)
        self._ax_ego.set_ylim(y - z, y + z)

        if observed_cones is not None and len(observed_cones) > 0:
            xy, cats = _observed_cones_xy_categories(np.asarray(observed_cones))
            self._obs_scatter_panel.set_offsets(xy)
            self._obs_scatter_panel.set_edgecolors([cone_color_from_category(c) for c in cats])
            self._obs_scatter_panel.set_visible(True)
        else:
            self._obs_scatter_panel.set_visible(False)

        if (
            action_steer is not None
            and action_accel is not None
            and speed_mps is not None
            and longitudinal_accel_mps2 is not None
            and yaw_rate_rad_s is not None
        ):
            steer_cmd = float(max(-1.0, min(1.0, action_steer)))
            accel_cmd = float(max(-1.0, min(1.0, action_accel)))
            v = float(max(0.0, speed_mps))
            yaw_r = float(yaw_rate_rad_s)
            long_a = float(longitudinal_accel_mps2)

            # Match the sim's limits (see src/sim/kinematics/bicycle_model.hpp):
            # - speed-limited steering -> lateral accel estimate
            # - combined grip: ax^2 + ay^2 <= (mu * g_eff)^2
            # - maxAccel scales the command along the longitudinal axis
            denom = 1.0 + max(0.0, _STEER_LIMIT_K) * v * v
            delta_max = _MAX_STEER_RAD / denom
            steer_target = steer_cmd * delta_max
            steer_target = max(-delta_max, min(delta_max, steer_target))
            steer_target = max(-1.4, min(1.4, steer_target))
            lat_set = (v * v * math.tan(steer_target) / _WHEELBASE_M) if _WHEELBASE_M > 1e-6 else 0.0

            g_eff = _GRAVITY + max(0.0, _DOWNFORCE_COEFF) * v * v
            amax = max(0.0, _FRICTION_MU) * max(0.0, g_eff)
            ay_clamped = max(-amax, min(amax, lat_set))
            ax_limit = math.sqrt(max(0.0, amax * amax - ay_clamped * ay_clamped))
            long_set = accel_cmd * _MAX_ACCEL_MPS2
            long_set = max(-ax_limit, min(ax_limit, long_set))
            lat_set = ay_clamped

            # Actual: body-frame lateral accel ≈ u * r; longitudinal from actuator state.
            lat_act = v * yaw_r
            lat_act = max(-amax, min(amax, lat_act))
            long_a = max(-ax_limit, min(ax_limit, long_a))

            # Plot: X = lateral, Y = longitudinal (G-G style).
            self._dot_setpoint.set_data([lat_set], [long_set])
            self._dot_actual.set_data([lat_act], [long_a])

            self._speed_hist.append(v * 3.6)
            buf = np.asarray(self._speed_hist, dtype=np.float64)
            n = int(buf.shape[0])
            if n > 0:
                t_axis = np.linspace(-(n - 1) * _SIM_DT_S, 0.0, n, dtype=np.float64)
                self._speed_line.set_data(t_axis, buf)
                ymax = max(30.0, float(np.max(buf)) * 1.12)
                ymax = min(_MAX_SPEED_MPS * 3.6 * 1.15, ymax)
                self._ax_speed.set_ylim(0.0, ymax)

        # Full redraw: the right panel view window moves each frame.
        self._canvas.draw()

        buf = np.frombuffer(self._canvas.buffer_rgba(), dtype=np.uint8)
        frame = buf.reshape(self._height, self._width, 4)[:, :, :3].copy()
        return frame

    def close(self) -> None:
        from matplotlib.pyplot import close as _mpl_close

        _mpl_close(self._fig)


def make_renderer(
    backend: str,
    *,
    positions_accessor: Callable[[], tuple[float, float]],
    heading_accessor: Callable[[], float],
    obs_cones_accessor: "Callable[[], np.ndarray] | None" = None,
    lap_accessor: "Callable[[], int] | None" = None,
    target_laps: int = 2,
    track: dict[str, np.ndarray],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    width: int,
    height: int,
    margin: int,
    fps: float,
    title: str,
) -> Any:
    b = backend.lower().strip()
    if b == "pygame":
        return RealtimeTrackRenderer(
            positions_accessor=positions_accessor,
            heading_accessor=heading_accessor,
            obs_cones_accessor=obs_cones_accessor,
            lap_accessor=lap_accessor,
            target_laps=target_laps,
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
    if b in ("matplotlib", "mpl"):
        return MplTrackRenderer(
            positions_accessor=positions_accessor,
            heading_accessor=heading_accessor,
            obs_cones_accessor=obs_cones_accessor,
            lap_accessor=lap_accessor,
            target_laps=target_laps,
            track=track,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            width=width,
            height=height,
            fps=fps,
            title=title,
        )
    raise ValueError(f"Unknown render backend {backend!r}; use 'pygame' or 'matplotlib'")
