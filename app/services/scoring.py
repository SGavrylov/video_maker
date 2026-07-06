"""Candidate segment scoring — pure functions, no I/O.

All component scores live on a 0–100 scale.  The total score is a weighted
sum with configurable weights::

    score = motion*0.35 + audio_energy*0.20 + dancer_visibility*0.25
          + framing*0.10 + visual_quality*0.10

When a component is unavailable (e.g. the video has no audio track) its
weight is removed and the remaining weights are renormalised, so silent
videos are still comparable on a 0–100 scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.settings import ScoringConfig, ScoreWeights


@dataclass(frozen=True)
class ComponentScores:
    """Per-component scores for one candidate window (0–100 each)."""

    motion: float
    audio_energy: float | None  # None when the video has no usable audio
    dancer_visibility: float
    framing: float
    visual_quality: float
    speech: float | None = None  # None when no transcript is available


def clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def normalize_to_100(value: float, low: float, high: float) -> float:
    """Linearly map ``[low, high] -> [0, 100]``, clipped."""
    if high <= low:
        return 50.0
    return 100.0 * clip01((value - low) / (high - low))


def robust_reference(values: np.ndarray, low_pct: float, high_pct: float) -> tuple[float, float]:
    """Video-wide percentile reference used to normalise window means."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(finite, low_pct))
    hi = float(np.percentile(finite, high_pct))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def motion_score(window_motion: np.ndarray, ref: tuple[float, float]) -> float:
    """Mean optical-flow magnitude of the window vs the whole-video reference."""
    if window_motion.size == 0:
        return 0.0
    return normalize_to_100(float(np.nanmean(window_motion)), *ref)


def audio_energy_score(window_rms: np.ndarray | None, ref: tuple[float, float]) -> float | None:
    """Mean RMS energy vs whole-video reference; None when audio is unavailable."""
    if window_rms is None or window_rms.size == 0:
        return None
    return normalize_to_100(float(np.nanmean(window_rms)), *ref)


def speech_score(
    window_coverage: np.ndarray | None, full_coverage: float
) -> float | None:
    """Speech presence in the window; None when no transcript is available.

    ``window_coverage`` holds the fraction (0–1) of each second covered by
    speech; a window whose mean coverage reaches ``full_coverage`` scores 100.
    """
    if window_coverage is None or window_coverage.size == 0:
        return None
    return normalize_to_100(float(np.nanmean(window_coverage)), 0.0, full_coverage)


def dancer_visibility_score(pose_visible: np.ndarray) -> float:
    """Percentage of sampled seconds in which a dancer pose was detected."""
    if pose_visible.size == 0:
        return 0.0
    return float(100.0 * np.nanmean(pose_visible.astype(float)))


def framing_frame_score(area_fraction: float, low: float, high: float) -> float:
    """Score how well the dancer's bbox area fits the target range.

    100 inside [low, high]; linear falloff to 0 at area 0 (too small / far
    away) and at 1.0 (dancer overflows the frame).
    """
    if area_fraction <= 0.0:
        return 0.0
    if low <= area_fraction <= high:
        return 100.0
    if area_fraction < low:
        return 100.0 * area_fraction / low
    return 100.0 * clip01((1.0 - area_fraction) / (1.0 - high))


def framing_score(
    pose_area: np.ndarray, pose_visible: np.ndarray, cfg: ScoringConfig
) -> float:
    """Mean framing quality across seconds where the dancer is visible."""
    visible = pose_visible.astype(bool)
    if not visible.any():
        return 0.0
    areas = pose_area[visible]
    scores = [
        framing_frame_score(float(a), cfg.framing_area_low, cfg.framing_area_high)
        for a in areas
        if np.isfinite(a)
    ]
    return float(np.mean(scores)) if scores else 0.0


def visual_quality_score(
    brightness: np.ndarray, sharpness: np.ndarray, cfg: ScoringConfig
) -> float:
    """Penalise dark and blurry sections; 0–100."""
    if brightness.size == 0:
        return 0.0
    mean_brightness = float(np.nanmean(brightness))
    mean_sharpness = float(np.nanmean(sharpness))

    if mean_brightness < cfg.brightness_low:
        b_score = 100.0 * mean_brightness / max(cfg.brightness_low, 1e-6)
    elif mean_brightness > cfg.brightness_high:
        b_score = 100.0 * clip01((255.0 - mean_brightness) / (255.0 - cfg.brightness_high))
    else:
        b_score = 100.0

    s_score = normalize_to_100(mean_sharpness, cfg.sharpness_blur_threshold, cfg.sharpness_good)
    # Blur is the harsher failure mode: weight sharpness slightly higher.
    return float(0.45 * b_score + 0.55 * s_score)


def total_score(components: ComponentScores, weights: ScoreWeights) -> float:
    """Weighted sum; renormalises weights when audio is unavailable."""
    pairs: list[tuple[float, float]] = [
        (components.motion, weights.motion),
        (components.dancer_visibility, weights.dancer_visibility),
        (components.framing, weights.framing),
        (components.visual_quality, weights.visual_quality),
    ]
    if components.audio_energy is not None:
        pairs.append((components.audio_energy, weights.audio_energy))
    if components.speech is not None:
        pairs.append((components.speech, weights.speech))
    weight_sum = sum(w for _, w in pairs)
    if weight_sum <= 0:
        return 0.0
    return float(min(100.0, max(0.0, sum(v * w for v, w in pairs) / weight_sum)))


def peak_motion_offset(window_motion: np.ndarray) -> float:
    """Offset in seconds of the window's most representative key moment.

    The centre of the strongest-motion second; falls back to the window
    centre when motion data is empty, non-finite or flat.
    """
    if window_motion.size == 0:
        return 0.0
    finite = window_motion[np.isfinite(window_motion)]
    if finite.size == 0 or float(np.max(finite)) <= float(np.min(finite)):
        return float(window_motion.size) / 2.0
    return float(np.nanargmax(window_motion)) + 0.5


# ---------------------------------------------------------------------------
# Candidate selection (non-max suppression on temporal overlap)
# ---------------------------------------------------------------------------

def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Intersection-over-union of two time intervals."""
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def select_candidates(
    candidates: list[dict],
    max_overlap: float,
    max_count: int,
) -> list[dict]:
    """Greedy NMS: keep highest-scored candidates whose overlap with every
    already accepted candidate stays below ``max_overlap`` (temporal IoU)."""
    ordered = sorted(candidates, key=lambda c: c["total_score"], reverse=True)
    accepted: list[dict] = []
    for cand in ordered:
        if len(accepted) >= max_count:
            break
        if all(
            temporal_iou(cand["start_time"], cand["end_time"], a["start_time"], a["end_time"])
            <= max_overlap
            for a in accepted
        ):
            accepted.append(cand)
    accepted.sort(key=lambda c: c["total_score"], reverse=True)
    return accepted


# ---------------------------------------------------------------------------
# Human-readable reason text
# ---------------------------------------------------------------------------

def build_reason(
    components: ComponentScores,
    visibility_pct: float,
    starts_on_beat: bool,
) -> str:
    """Explain in one sentence why this segment scored the way it did."""
    parts: list[str] = []

    if components.motion >= 75:
        parts.append("High movement intensity")
    elif components.motion >= 45:
        parts.append("Moderate movement intensity")
    else:
        parts.append("Low movement intensity")

    if components.audio_energy is None:
        parts.append("no audio track")
    elif components.audio_energy >= 70:
        parts.append("strong audio energy")
    elif components.audio_energy >= 40:
        parts.append("steady audio energy")
    else:
        parts.append("quiet audio")

    parts.append(f"dancer visible in {visibility_pct:.0f}% of sampled frames")

    if components.framing >= 70:
        parts.append("well-framed subject")
    elif components.framing < 35 and visibility_pct > 0:
        parts.append("subject framing could be better")

    if components.visual_quality < 40:
        parts.append("footage is dark or soft")

    if components.speech is not None and components.speech >= 60:
        parts.append("contains vocals/speech")

    sentence = ", ".join(parts)
    if starts_on_beat:
        sentence += ", and the segment begins near a beat"
    return sentence + "."
