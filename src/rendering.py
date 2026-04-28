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
from typing import Any, Callable, Optional

import numpy as np

# --- Visual theme (match track.py save jpeg) --------------------------------
_BG = "#0b1b2b"
_CONE_LEFT = "#2f80ed"
_CONE_RIGHT = "#f2c94c"
_CENTERLINE = "#ffffff"
_EGO = "#f2994a"
_EGO_HEAD_LEN = 3.0  # meters, same arrow length as track.py preview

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
_EGO_PANEL_WIDTH_FRAC_OF_H = 0.40  # panel_width = this * output_height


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
        c_line = (255, 255, 255)
        c_ego = pygame.Color(_EGO)

        cone_radius = max(2, self._w // 200)

        while not self._stop.is_set():
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self._stop.set()
                    break

            screen.fill(bg)

            for i in range(len(self._cone_l)):
                pygame.draw.circle(screen, c_left, (int(self._cone_l[i, 0]), int(self._cone_l[i, 1])), cone_radius)
            for i in range(len(self._cone_r)):
                pygame.draw.circle(screen, c_right, (int(self._cone_r[i, 0]), int(self._cone_r[i, 1])), cone_radius)

            if len(self._center_scr) >= 2:
                _draw_centerline_pygame(screen, c_line, self._center_scr, width=1)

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
                cones_world = self._obs_cones()
                if cones_world is not None and len(cones_world) > 0:
                    cones_scr = _world_to_screen(
                        cones_world,
                        self._xmin, self._xmax, self._ymin, self._ymax,
                        self._w, self._h, self._margin,
                    )
                    hs = cone_radius + 3  # half-side of the highlight square
                    for i in range(len(cones_scr)):
                        px_c, py_c = int(cones_scr[i, 0]), int(cones_scr[i, 1])
                        pygame.draw.rect(
                            screen, (255, 255, 255),
                            pygame.Rect(px_c - hs, py_c - hs, 2 * hs, 2 * hs),
                            2,
                        )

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
        if "cones_left" in tr:
            ax.scatter(tr["cones_left"][:, 0], tr["cones_left"][:, 1], s=8, c=_CONE_LEFT, zorder=2)
        if "cones_right" in tr:
            ax.scatter(tr["cones_right"][:, 0], tr["cones_right"][:, 1], s=8, c=_CONE_RIGHT, zorder=2)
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
        ax.set_xlim(self._xmin, self._xmax)
        ax.set_ylim(self._ymin, self._ymax)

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
                cones = self._obs_cones()
                if cones is not None and len(cones) > 0:
                    obs_scatter.set_offsets(cones)
                    obs_scatter.set_visible(True)
                else:
                    obs_scatter.set_visible(False)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(dt)
        self._window_closed.set()
        plt.close(fig)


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
    ) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Polygon
        from matplotlib.patches import FancyArrowPatch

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
        ax_map = fig.add_axes([0, 0, map_frac, 1])
        ax_map.set_facecolor(_BG)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xlim(xmin, xmax)
        ax_map.set_ylim(ymin, ymax)
        ax_map.axis("off")

        ax_ego = fig.add_axes([map_frac, 0, 1 - map_frac, 1])
        ax_ego.set_facecolor(_BG)
        ax_ego.set_aspect("equal", adjustable="box")
        ax_ego.axis("off")

        if "cones_left" in track:
            ax_map.scatter(
                track["cones_left"][:, 0],
                track["cones_left"][:, 1],
                s=8,
                c=_CONE_LEFT,
                zorder=2,
            )
            ax_ego.scatter(
                track["cones_left"][:, 0],
                track["cones_left"][:, 1],
                s=10,
                c=_CONE_LEFT,
                zorder=2,
            )
        if "cones_right" in track:
            ax_map.scatter(
                track["cones_right"][:, 0],
                track["cones_right"][:, 1],
                s=8,
                c=_CONE_RIGHT,
                zorder=2,
            )
            ax_ego.scatter(
                track["cones_right"][:, 0],
                track["cones_right"][:, 1],
                s=10,
                c=_CONE_RIGHT,
                zorder=2,
            )
        if "centerline" in track:
            cl = track["centerline"]
            ax_map.plot(cl[:, 0], cl[:, 1], lw=1.0, ls="--", c=_CENTERLINE, alpha=0.9, zorder=1)
            ax_ego.plot(cl[:, 0], cl[:, 1], lw=1.0, ls="--", c=_CENTERLINE, alpha=0.65, zorder=1)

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

        self._ax_map = ax_map
        self._ax_ego = ax_ego
        self._fig = fig

    def render_frame(
        self,
        pos_xy: tuple[float, float],
        heading_rad: float,
        observed_cones: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Draw ego and optionally highlight observed cones; return (H, W, 3) uint8 RGB.

        Parameters
        ----------
        observed_cones
            Nx2 float64 array of world-frame (x, y) positions of cones currently
            visible to the policy.  Pass ``None`` or an empty array to show none.
        """
        x, y = pos_xy
        th = heading_rad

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
            self._obs_scatter_panel.set_offsets(observed_cones.reshape(-1, 2))
            self._obs_scatter_panel.set_visible(True)
        else:
            self._obs_scatter_panel.set_visible(False)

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
