"""Stage 2 (visual) — per-second motion, quality and pose timeline.

Streams the video frame-by-frame (never loads it into memory), sampling at a
configurable rate.  For each sampled frame it computes:

* motion       — mean dense optical-flow magnitude vs the previous sample
* brightness   — mean luma
* sharpness    — variance of the Laplacian (blur detector)
* pose         — dancer visibility / centre / bbox via MediaPipe Pose

Samples are then aggregated into per-second bins for windowed scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.settings import get_settings
from app.services.pose import PoseTracker
from app.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class VisualTimeline:
    """Per-second feature arrays; index i covers second [i, i+1)."""

    n_seconds: int
    motion: np.ndarray          # mean flow magnitude, px/frame at analysis scale
    brightness: np.ndarray      # 0..255
    sharpness: np.ndarray       # laplacian variance
    pose_visible: np.ndarray    # fraction of samples with a detected pose, 0..1
    pose_area: np.ndarray       # bbox area fraction (nan when never visible)
    pose_cx: np.ndarray         # normalised centre x (nan when never visible)
    pose_cy: np.ndarray         # normalised centre y


def analyze_visual(
    video_path: str | Path,
    duration: float,
    fps: float,
    progress_cb: Callable[[float], None] | None = None,
) -> VisualTimeline:
    """Stream the video and build the per-second visual feature timeline."""
    settings = get_settings()
    cfg = settings.analysis
    step = max(1, int(round(fps / cfg.sample_fps)))
    n_seconds = max(1, int(np.ceil(duration)))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    bins: list[dict[str, list[float]]] = [
        {"motion": [], "brightness": [], "sharpness": [], "visible": [], "area": [],
         "cx": [], "cy": []}
        for _ in range(n_seconds)
    ]

    prev_gray: np.ndarray | None = None
    frame_index = 0
    sample_index = 0
    total_frames = max(1, int(round(duration * fps)))

    with PoseTracker() as tracker:
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_index % step != 0:
                frame_index += 1
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                frame_index += 1
                continue

            t = frame_index / fps
            second = min(n_seconds - 1, int(t))
            bin_ = bins[second]

            scale = cfg.flow_width / frame.shape[1]
            small = cv2.resize(
                frame, (cfg.flow_width, max(2, int(frame.shape[0] * scale)))
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            bin_["brightness"].append(float(gray.mean()))
            bin_["sharpness"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

            if prev_gray is not None and prev_gray.shape == gray.shape:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
                )
                magnitude = np.linalg.norm(flow, axis=2)
                bin_["motion"].append(float(magnitude.mean()))
            prev_gray = gray

            if sample_index % max(1, cfg.pose_sample_stride) == 0:
                obs = tracker.process(frame)
                bin_["visible"].append(1.0 if obs.detected else 0.0)
                if obs.detected:
                    bin_["area"].append(obs.bbox_area)
                    bin_["cx"].append(obs.cx)
                    bin_["cy"].append(obs.cy)

            sample_index += 1
            frame_index += 1
            if progress_cb is not None and sample_index % 30 == 0:
                progress_cb(min(1.0, frame_index / total_frames))

    cap.release()

    def _agg(key: str, default: float = np.nan) -> np.ndarray:
        return np.array(
            [float(np.mean(b[key])) if b[key] else default for b in bins], dtype=np.float64
        )

    timeline = VisualTimeline(
        n_seconds=n_seconds,
        motion=_fill_gaps(_agg("motion"), fallback=0.0),
        brightness=_fill_gaps(_agg("brightness"), fallback=0.0),
        sharpness=_fill_gaps(_agg("sharpness"), fallback=0.0),
        pose_visible=_fill_gaps(_agg("visible"), fallback=0.0),
        pose_area=_agg("area"),
        pose_cx=_agg("cx"),
        pose_cy=_agg("cy"),
    )
    log.info(
        "visual analysis complete",
        seconds=n_seconds,
        samples=sample_index,
        pose_visible_pct=round(100 * float(np.nanmean(timeline.pose_visible)), 1),
    )
    return timeline


def _fill_gaps(values: np.ndarray, fallback: float) -> np.ndarray:
    """Replace NaN bins (seconds with no sample) with the previous value."""
    out = values.copy()
    last = fallback
    for i in range(out.size):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    return out
