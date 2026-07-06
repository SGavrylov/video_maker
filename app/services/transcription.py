"""Whisper transcription of the video's audio track (roadmap item 1).

Uses `faster-whisper <https://github.com/SYSTRAN/faster-whisper>`_ with
word-level timestamps.  Like librosa in :mod:`app.services.audio_analysis`,
the dependency is optional: when it is not installed (or the video has no
audio) ``Transcript.available`` is False and the pipeline degrades
gracefully — no speech scoring signal, no subtitles.

Transcripts are stored once per video in SQLite so analysis and every
render of that video reuse them.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.models import db
from app.settings import get_settings
from app.utils.ffmpeg import extract_audio_wav
from app.utils.logging import get_logger

log = get_logger(__name__)

try:
    from faster_whisper import WhisperModel

    _WHISPER_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    WhisperModel = None  # type: ignore[assignment,misc]
    _WHISPER_AVAILABLE = False

#: Whisper models expect 16 kHz mono input.
WHISPER_SAMPLE_RATE = 16000


def whisper_available() -> bool:
    return _WHISPER_AVAILABLE


@dataclass(frozen=True)
class Word:
    """One transcribed word with absolute (whole-video) timestamps."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SpeechSegment:
    """A contiguous utterance as returned by Whisper."""

    text: str
    start: float
    end: float
    words: tuple[Word, ...] = ()


@dataclass
class Transcript:
    available: bool
    language: str | None = None
    model: str | None = None
    segments: list[SpeechSegment] = field(default_factory=list)

    def all_words(self) -> list[Word]:
        return [w for seg in self.segments for w in seg.words]


# ---------------------------------------------------------------------------
# Serialisation (SQLite stores the transcript as JSON)
# ---------------------------------------------------------------------------

def transcript_to_segments_payload(transcript: Transcript) -> list[dict[str, Any]]:
    return [
        {
            "text": seg.text,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "words": [
                {"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3)}
                for w in seg.words
            ],
        }
        for seg in transcript.segments
    ]


def transcript_from_row(row: dict[str, Any] | None) -> Transcript:
    """Rebuild a Transcript from a ``transcripts`` DB row (None -> unavailable)."""
    if row is None:
        return Transcript(available=False)
    segments = [
        SpeechSegment(
            text=seg["text"],
            start=float(seg["start"]),
            end=float(seg["end"]),
            words=tuple(
                Word(text=w["text"], start=float(w["start"]), end=float(w["end"]))
                for w in seg.get("words", [])
            ),
        )
        for seg in row["segments"]
    ]
    return Transcript(
        available=True,
        language=row.get("language"),
        model=row.get("model"),
        segments=segments,
    )


# ---------------------------------------------------------------------------
# Candidate signal — pure, testable
# ---------------------------------------------------------------------------

def speech_coverage_per_second(transcript: Transcript, duration: float) -> np.ndarray:
    """Fraction (0–1) of each second that is covered by speech.

    Used by the segmenter as an additional scoring signal: windows that
    contain vocals/spoken hooks tend to retain viewers better.
    """
    n_seconds = max(1, int(np.ceil(duration)))
    coverage = np.zeros(n_seconds, dtype=np.float64)
    for seg in transcript.segments:
        start = max(0.0, seg.start)
        end = min(float(n_seconds), seg.end)
        if end <= start:
            continue
        first, last = int(start), min(n_seconds - 1, int(np.ceil(end)) - 1)
        for sec in range(first, last + 1):
            overlap = min(end, sec + 1.0) - max(start, float(sec))
            coverage[sec] += max(0.0, overlap)
    return np.clip(coverage, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Whisper invocation
# ---------------------------------------------------------------------------

def transcribe_video(video_path: str | Path) -> Transcript:
    """Run Whisper over the video's audio track; degrades to unavailable."""
    if not _WHISPER_AVAILABLE:
        log.warning("faster-whisper not installed; transcription disabled")
        return Transcript(available=False)

    settings = get_settings()
    cfg = settings.transcription

    with tempfile.TemporaryDirectory(prefix="dsp_whisper_") as tmp:
        wav_path = extract_audio_wav(
            video_path, Path(tmp) / "audio.wav", sample_rate=WHISPER_SAMPLE_RATE
        )
        if wav_path is None:
            log.info("no audio track; skipping transcription", video=str(video_path))
            return Transcript(available=False)

        models_dir = settings.paths.data_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            language, segments = _run_whisper(
                wav_path, cfg, models_dir, cfg.device, cfg.compute_type
            )
        except Exception as exc:
            # `device: auto` picks CUDA on machines whose driver stack is
            # incomplete (e.g. "libcublas.so.12 not found") and the failure
            # only surfaces mid-transcription — retry once on plain CPU.
            if cfg.device.lower() == "cpu":
                raise
            log.warning(
                "whisper failed on configured device; retrying on CPU",
                device=cfg.device, error=str(exc),
            )
            language, segments = _run_whisper(wav_path, cfg, models_dir, "cpu", "int8")

    log.info(
        "transcription complete",
        segments=len(segments),
        language=language,
        seconds=round(time.monotonic() - started, 1),
    )
    return Transcript(
        available=True,
        language=language,
        model=cfg.model_size,
        segments=segments,
    )


def _run_whisper(
    wav_path: Path,
    cfg: Any,
    models_dir: Path,
    device: str,
    compute_type: str,
) -> tuple[str | None, list[SpeechSegment]]:
    """One full Whisper pass; the segment generator is drained here so any
    backend failure raises inside this function (and can be retried on CPU)."""
    model = WhisperModel(
        cfg.model_size,
        device=device,
        compute_type=compute_type,
        download_root=str(models_dir),
    )
    raw_segments, info = model.transcribe(
        str(wav_path),
        language=cfg.language or None,
        beam_size=cfg.beam_size,
        word_timestamps=True,
        vad_filter=True,
    )

    segments: list[SpeechSegment] = []
    for seg in raw_segments:  # generator: transcription happens here
        words = tuple(
            Word(text=w.word.strip(), start=float(w.start), end=float(w.end))
            for w in (seg.words or [])
            if w.word and w.word.strip()
        )
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            SpeechSegment(text=text, start=float(seg.start), end=float(seg.end), words=words)
        )
    return info.language, segments


def transcribe_and_store(video_id: int, force: bool = False) -> dict[str, Any] | None:
    """Transcribe a video and persist the result; returns the stored row.

    Returns the existing row untouched when a transcript already exists and
    ``force`` is False; returns None when transcription is unavailable.
    """
    video = db.get_video(video_id)
    if video is None:
        raise ValueError(f"Unknown video id: {video_id}")
    existing = db.get_transcript(video_id)
    if existing is not None and not force:
        return existing

    transcript = transcribe_video(video["path"])
    if not transcript.available:
        return None
    db.save_transcript(
        video_id,
        language=transcript.language,
        model=transcript.model,
        segments=transcript_to_segments_payload(transcript),
    )
    return db.get_transcript(video_id)


def get_or_create_transcript(video: dict[str, Any]) -> Transcript:
    """Load the stored transcript, transcribing first if analysis-time
    transcription is enabled and possible. Never raises on Whisper failure."""
    row = db.get_transcript(video["id"])
    if row is not None:
        return transcript_from_row(row)

    settings = get_settings()
    if not settings.transcription.enabled_in_analysis:
        return Transcript(available=False)
    if not video.get("has_audio") or not _WHISPER_AVAILABLE:
        return Transcript(available=False)
    try:
        row = transcribe_and_store(video["id"])
    except Exception as exc:
        log.warning("transcription failed; continuing without speech signal", error=str(exc))
        return Transcript(available=False)
    return transcript_from_row(row)
