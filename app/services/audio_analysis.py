"""Stage 2 (audio) — RMS energy per second and beat detection via librosa.

Degrades gracefully: if the video has no audio track or librosa is not
installed, ``AudioFeatures.available`` is False and scoring renormalises
weights without the audio component.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.settings import get_settings
from app.utils.ffmpeg import extract_audio_wav
from app.utils.logging import get_logger

log = get_logger(__name__)

try:
    import librosa

    _LIBROSA_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    librosa = None  # type: ignore[assignment]
    _LIBROSA_AVAILABLE = False


@dataclass
class AudioFeatures:
    available: bool
    rms_per_second: np.ndarray = field(default_factory=lambda: np.zeros(0))
    beat_times: list[float] = field(default_factory=list)
    tempo_bpm: float | None = None


def analyze_audio(video_path: str | Path, duration: float) -> AudioFeatures:
    """Extract per-second RMS energy and beat times from the video's audio."""
    if not _LIBROSA_AVAILABLE:
        log.warning("librosa not installed; audio scoring disabled")
        return AudioFeatures(available=False)

    settings = get_settings()
    sr = settings.analysis.audio_sample_rate

    with tempfile.TemporaryDirectory(prefix="dsp_audio_") as tmp:
        wav_path = extract_audio_wav(video_path, Path(tmp) / "audio.wav", sample_rate=sr)
        if wav_path is None:
            log.info("no audio track found", video=str(video_path))
            return AudioFeatures(available=False)
        try:
            y, sr_loaded = librosa.load(str(wav_path), sr=sr, mono=True)
        except Exception as exc:
            log.warning("failed to load extracted audio", error=str(exc))
            return AudioFeatures(available=False)

    if y.size == 0 or not np.isfinite(y).any():
        return AudioFeatures(available=False)

    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    frame_times = librosa.frames_to_time(np.arange(rms.size), sr=sr_loaded, hop_length=hop)

    n_seconds = max(1, int(np.ceil(duration)))
    rms_per_second = np.zeros(n_seconds, dtype=np.float64)
    second_idx = np.clip(frame_times.astype(int), 0, n_seconds - 1)
    counts = np.zeros(n_seconds, dtype=np.float64)
    np.add.at(rms_per_second, second_idx, rms)
    np.add.at(counts, second_idx, 1.0)
    rms_per_second = np.divide(
        rms_per_second, counts, out=np.zeros_like(rms_per_second), where=counts > 0
    )

    beat_times: list[float] = []
    tempo: float | None = None
    try:
        tempo_arr, beat_frames = librosa.beat.beat_track(y=y, sr=sr_loaded, hop_length=hop)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr_loaded, hop_length=hop).tolist()
        tempo = float(np.atleast_1d(tempo_arr)[0])
    except Exception as exc:
        log.warning("beat tracking failed; continuing without beats", error=str(exc))

    log.info(
        "audio analyzed",
        seconds=n_seconds,
        beats=len(beat_times),
        tempo=round(tempo, 1) if tempo else None,
    )
    return AudioFeatures(
        available=True,
        rms_per_second=rms_per_second,
        beat_times=beat_times,
        tempo_bpm=tempo,
    )


def nearest_beat(t: float, beat_times: list[float]) -> float | None:
    """Return the beat time closest to ``t``, or None when no beats exist."""
    if not beat_times:
        return None
    arr = np.asarray(beat_times)
    return float(arr[int(np.argmin(np.abs(arr - t)))])
