"""Stage 3 — dancer-following 9:16 crop mathematics (pure, unit-testable).

The renderer feeds raw dancer-centre observations (with gaps where detection
failed) into :func:`build_crop_track`, which produces one clamped, smoothed
crop rectangle per output frame.  Zoom (Stage 5) is applied by shrinking the
crop window around the dancer centre with cosine easing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.settings import CropConfig, ZoomConfig

ASPECT_W, ASPECT_H = 9, 16


@dataclass(frozen=True)
class CropWindow:
    """A crop rectangle in source pixel coordinates (x, y = top-left)."""

    x: int
    y: int
    width: int
    height: int


def crop_size_for_mode(
    src_width: int, src_height: int, mode: str, cfg: CropConfig
) -> tuple[int, int]:
    """Base 9:16 crop size for a mode, guaranteed to fit inside the source.

    ``full_body`` keeps the full source height; ``upper_body`` / ``close_up``
    keep a configurable fraction of it, giving a tighter view.
    """
    fraction = cfg.mode_height_fraction.get(mode)
    if fraction is None:
        raise ValueError(
            f"Unknown crop mode {mode!r}; expected one of {sorted(cfg.mode_height_fraction)}"
        )
    crop_h = src_height * fraction
    crop_w = crop_h * ASPECT_W / ASPECT_H
    if crop_w > src_width:  # narrow sources: fit width, shrink height
        crop_w = float(src_width)
        crop_h = crop_w * ASPECT_H / ASPECT_W
        crop_h = min(crop_h, float(src_height))
        crop_w = crop_h * ASPECT_W / ASPECT_H
    return max(2, int(round(crop_w)) // 2 * 2), max(2, int(round(crop_h)) // 2 * 2)


def clamp_window(
    cx: float, cy: float, crop_w: int, crop_h: int, src_w: int, src_h: int
) -> CropWindow:
    """Centre a crop_w×crop_h window on (cx, cy), clamped inside the source."""
    x = int(round(cx - crop_w / 2))
    y = int(round(cy - crop_h / 2))
    x = max(0, min(x, src_w - crop_w))
    y = max(0, min(y, src_h - crop_h))
    return CropWindow(x=x, y=y, width=crop_w, height=crop_h)


def fill_missing_centers(
    raw_centers: list[tuple[float, float] | None],
    hold_frames: int,
    default: tuple[float, float],
) -> list[tuple[float, float]]:
    """Resolve detection gaps.

    Short gaps (≤ ``hold_frames``) reuse the last reliable position; longer
    outages drift back toward the frame centre (``default``) so a vanished
    dancer doesn't pin the crop to a stale corner.  Leading gaps use the
    first available detection (or the default when there is none).
    """
    n = len(raw_centers)
    first_known = next((c for c in raw_centers if c is not None), None)
    if first_known is None:
        return [default] * n

    out: list[tuple[float, float]] = []
    last = first_known
    gap = 0
    for center in raw_centers:
        if center is not None:
            last = center
            gap = 0
            out.append(center)
        else:
            gap += 1
            if gap <= hold_frames:
                out.append(last)
            else:
                # ease toward the default over the same number of frames again
                blend = min(1.0, (gap - hold_frames) / max(1, hold_frames))
                out.append(
                    (
                        last[0] + (default[0] - last[0]) * blend,
                        last[1] + (default[1] - last[1]) * blend,
                    )
                )
    return out


def smooth_centers(
    centers: list[tuple[float, float]],
    alpha: float,
    max_step_px: float,
) -> list[tuple[float, float]]:
    """EMA smoothing plus a per-frame speed limit to kill crop jitter."""
    if not centers:
        return []
    smoothed: list[tuple[float, float]] = [centers[0]]
    for cx, cy in centers[1:]:
        px, py = smoothed[-1]
        nx = px + alpha * (cx - px)
        ny = py + alpha * (cy - py)
        dx, dy = nx - px, ny - py
        dist = float(np.hypot(dx, dy))
        if dist > max_step_px > 0:
            scale = max_step_px / dist
            nx, ny = px + dx * scale, py + dy * scale
        smoothed.append((nx, ny))
    return smoothed


def interpolate_centers(
    sampled: list[tuple[int, tuple[float, float]]],
    n_frames: int,
    max_gap: int | None = None,
) -> list[tuple[float, float] | None]:
    """Expand sparse ``(frame_index, center)`` samples to one entry per frame.

    Frames between two samples are linearly interpolated unless the gap
    exceeds ``max_gap`` frames (detection was lost for too long) — those stay
    None and are resolved later by :func:`fill_missing_centers`.
    """
    result: list[tuple[float, float] | None] = [None] * n_frames
    if not sampled:
        return result
    sampled = sorted(sampled, key=lambda s: s[0])
    for (i0, c0), (i1, c1) in zip(sampled, sampled[1:]):
        span = max(1, i1 - i0)
        if max_gap is not None and span > max_gap:
            if 0 <= i0 < n_frames:
                result[i0] = c0
            continue
        for i in range(max(0, i0), min(i1, n_frames)):
            t = (i - i0) / span
            result[i] = (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t)
    last_i, last_c = sampled[-1]
    if 0 <= last_i < n_frames:
        result[last_i] = last_c
    first_i, first_c = sampled[0]
    edge = max_gap if max_gap is not None else n_frames
    for i in range(max(0, first_i - edge), min(first_i, n_frames)):
        result[i] = first_c
    for i in range(last_i + 1, min(n_frames, last_i + 1 + edge)):
        result[i] = last_c
    return result


def build_crop_track(
    raw_centers: list[tuple[float, float] | None],
    src_w: int,
    src_h: int,
    mode: str,
    fps: float,
    cfg: CropConfig,
) -> list[CropWindow]:
    """Turn per-frame dancer centres (pixels, gaps allowed) into crop windows."""
    crop_w, crop_h = crop_size_for_mode(src_w, src_h, mode, cfg)
    default = (src_w / 2.0, src_h / 2.0)
    hold_frames = max(1, int(round(cfg.hold_last_position_seconds * fps)))
    filled = fill_missing_centers(raw_centers, hold_frames, default)
    smoothed = smooth_centers(filled, cfg.ema_alpha, cfg.max_center_speed_px)
    return [clamp_window(cx, cy, crop_w, crop_h, src_w, src_h) for cx, cy in smoothed]


# ---------------------------------------------------------------------------
# Stage 5 — zoom
# ---------------------------------------------------------------------------

def zoom_scale_at(t: float, event_start: float, cfg: ZoomConfig) -> float:
    """Zoom factor at segment-relative time ``t``.

    Cosine-eased 1.0 → max_scale → 1.0 over ``cfg.duration_seconds``,
    centred on the strongest movement moment.
    """
    progress = (t - event_start) / cfg.duration_seconds
    if progress <= 0.0 or progress >= 1.0:
        return 1.0
    # raised-cosine bump: smooth ease-in and ease-out
    bump = 0.5 * (1.0 - np.cos(2.0 * np.pi * progress))
    return float(1.0 + (cfg.max_scale - 1.0) * bump)


def apply_zoom(window: CropWindow, scale: float, src_w: int, src_h: int) -> CropWindow:
    """Shrink a crop window by ``scale`` around its own centre (dancer centre)."""
    if scale <= 1.0:
        return window
    new_w = max(2, int(round(window.width / scale)) // 2 * 2)
    new_h = max(2, int(round(new_w * ASPECT_H / ASPECT_W)) // 2 * 2)
    cx = window.x + window.width / 2.0
    cy = window.y + window.height / 2.0
    return clamp_window(cx, cy, new_w, new_h, src_w, src_h)


def pick_zoom_moment(
    motion_per_second: np.ndarray,
    segment_start: float,
    segment_duration: float,
    cfg: ZoomConfig,
) -> float:
    """Segment-relative time at which the zoom event should *start*.

    Picks the second with the strongest motion inside the segment (excluding
    edge margins) and centres the zoom bump on it.
    """
    margin = cfg.edge_margin_seconds
    lo_t = margin
    hi_t = max(lo_t + 1e-3, segment_duration - margin - cfg.duration_seconds)

    lo = int(np.floor(segment_start + lo_t))
    hi = int(np.ceil(segment_start + min(segment_duration, hi_t + cfg.duration_seconds)))
    hi = min(hi, motion_per_second.size)
    if hi <= lo:
        peak_abs = segment_start + segment_duration / 2.0
    else:
        window = motion_per_second[lo:hi]
        peak_abs = lo + int(np.argmax(window)) + 0.5
    peak_rel = peak_abs - segment_start
    start_rel = peak_rel - cfg.duration_seconds / 2.0
    return float(np.clip(start_rel, lo_t, hi_t))
