"""Stage 2 — candidate segment generation.

Slides windows of the configured durations over the per-second feature
timeline, scores each window, snaps starts to nearby beats, suppresses
heavily overlapping candidates and persists the winners to SQLite.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from app.models import db
from app.services import scoring
from app.services.audio_analysis import AudioFeatures, analyze_audio, nearest_beat
from app.services.transcription import get_or_create_transcript, speech_coverage_per_second
from app.services.visual_analysis import VisualTimeline, analyze_visual
from app.settings import get_settings
from app.utils.logging import get_logger

log = get_logger(__name__)


def analyze_video(
    video_id: int, progress_cb: Callable[[float], None] | None = None
) -> list[dict[str, Any]]:
    """Run the full Stage-2 analysis for an inspected video; returns segments."""
    video = db.get_video(video_id)
    if video is None:
        raise ValueError(f"Unknown video id: {video_id}")

    db.set_video_status(video_id, "analyzing")
    try:
        audio = analyze_audio(video["path"], duration=video["duration"])
        transcript = get_or_create_transcript(video)
        speech = (
            speech_coverage_per_second(transcript, video["duration"])
            if transcript.available
            else None
        )
        timeline = analyze_visual(
            video["path"],
            duration=video["duration"],
            fps=video["fps"],
            progress_cb=progress_cb,
        )
        candidates = generate_candidates(timeline, audio, video["duration"], speech=speech)
        db.replace_segments(video_id, candidates)
        db.set_video_status(video_id, "analyzed")
    except Exception as exc:
        db.set_video_status(video_id, "failed", error=str(exc))
        log.error("analysis failed", video_id=video_id, error=str(exc))
        raise
    segments = db.list_segments(video_id)
    log.info("analysis complete", video_id=video_id, candidates=len(segments))
    return segments


def generate_candidates(
    timeline: VisualTimeline,
    audio: AudioFeatures,
    duration: float,
    speech: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Score sliding windows and pick a diverse, high-scoring candidate set."""
    settings = get_settings()
    seg_cfg = settings.segments
    score_cfg = settings.scoring

    motion_ref = scoring.robust_reference(
        timeline.motion, score_cfg.norm_low_percentile, score_cfg.norm_high_percentile
    )
    audio_ref = (
        scoring.robust_reference(
            audio.rms_per_second, score_cfg.norm_low_percentile, score_cfg.norm_high_percentile
        )
        if audio.available
        else (0.0, 1.0)
    )

    raw: list[dict[str, Any]] = []
    for window in seg_cfg.candidate_durations:
        if window > duration:
            continue
        start = 0.0
        while start + window <= duration + 1e-6:
            raw.append(
                _score_window(
                    start, window, timeline, audio, speech, motion_ref, audio_ref, score_cfg
                )
            )
            start += seg_cfg.window_stride_seconds

    if not raw:  # video shorter than the shortest window: score it whole
        raw.append(
            _score_window(
                0.0, duration, timeline, audio, speech, motion_ref, audio_ref, score_cfg
            )
        )

    viable = [c for c in raw if c["total_score"] >= seg_cfg.min_total_score]
    if len(viable) < seg_cfg.min_candidates:
        viable = raw  # low-quality footage: still show the best of what exists

    selected = scoring.select_candidates(
        viable, max_overlap=seg_cfg.max_overlap, max_count=seg_cfg.max_candidates
    )
    for cand in selected:
        _snap_to_beat(cand, audio, duration, seg_cfg.beat_snap_seconds)
    log.info("candidates generated", raw=len(raw), selected=len(selected))
    return selected


def _score_window(
    start: float,
    window: float,
    timeline: VisualTimeline,
    audio: AudioFeatures,
    speech: np.ndarray | None,
    motion_ref: tuple[float, float],
    audio_ref: tuple[float, float],
    score_cfg: Any,
) -> dict[str, Any]:
    lo = int(start)
    hi = max(lo + 1, int(np.ceil(start + window)))
    hi = min(hi, timeline.n_seconds)

    motion = scoring.motion_score(timeline.motion[lo:hi], motion_ref)
    audio_score = (
        scoring.audio_energy_score(audio.rms_per_second[lo:hi], audio_ref)
        if audio.available and audio.rms_per_second.size >= hi
        else (scoring.audio_energy_score(audio.rms_per_second[lo:], audio_ref)
              if audio.available else None)
    )
    visibility = scoring.dancer_visibility_score(timeline.pose_visible[lo:hi])
    framing = scoring.framing_score(
        timeline.pose_area[lo:hi], timeline.pose_visible[lo:hi] > 0.5, score_cfg
    )
    quality = scoring.visual_quality_score(
        timeline.brightness[lo:hi], timeline.sharpness[lo:hi], score_cfg
    )
    speech_val = scoring.speech_score(
        speech[lo:hi] if speech is not None else None, score_cfg.speech_full_coverage
    )

    components = scoring.ComponentScores(
        motion=motion,
        audio_energy=audio_score,
        dancer_visibility=visibility,
        framing=framing,
        visual_quality=quality,
        speech=speech_val,
    )
    total = scoring.total_score(components, score_cfg.weights)
    return {
        "start_time": round(start, 3),
        "end_time": round(start + window, 3),
        "duration": round(window, 3),
        "total_score": round(total, 2),
        "motion_score": round(motion, 2),
        "audio_energy_score": round(audio_score, 2) if audio_score is not None else None,
        "dancer_visibility_score": round(visibility, 2),
        "framing_score": round(framing, 2),
        "visual_quality_score": round(quality, 2),
        "speech_score": round(speech_val, 2) if speech_val is not None else None,
        "key_moment": round(start + scoring.peak_motion_offset(timeline.motion[lo:hi]), 3),
        "starts_on_beat": False,
        "reason": "",  # filled after beat snapping
        "_components": components,
    }


def _snap_to_beat(
    cand: dict[str, Any], audio: AudioFeatures, duration: float, snap_window: float
) -> None:
    """Shift the candidate start to the nearest beat within the snap window."""
    starts_on_beat = False
    if audio.available and audio.beat_times:
        beat = nearest_beat(cand["start_time"], audio.beat_times)
        if beat is not None and abs(beat - cand["start_time"]) <= snap_window:
            shift = beat - cand["start_time"]
            new_start = max(0.0, cand["start_time"] + shift)
            new_end = min(duration, new_start + cand["duration"])
            new_start = max(0.0, new_end - cand["duration"])
            cand["start_time"] = round(new_start, 3)
            cand["end_time"] = round(new_end, 3)
            starts_on_beat = True
    # keep the key moment inside the (possibly shifted) segment bounds
    cand["key_moment"] = round(
        min(max(cand["key_moment"], cand["start_time"]), cand["end_time"]), 3
    )
    cand["starts_on_beat"] = starts_on_beat
    components: scoring.ComponentScores = cand.pop("_components")
    cand["reason"] = scoring.build_reason(
        components,
        visibility_pct=cand["dancer_visibility_score"],
        starts_on_beat=starts_on_beat,
    )
