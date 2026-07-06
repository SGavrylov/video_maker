"""Thin wrappers around ffmpeg / ffprobe subprocesses."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from app.utils.logging import get_logger

log = get_logger(__name__)


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg/ffprobe invocation fails."""


def ensure_ffmpeg_available() -> None:
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            raise FFmpegError(
                f"'{binary}' not found on PATH. Install FFmpeg (e.g. `apt-get install ffmpeg`)."
            )


def run_ffmpeg(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
    """Run an ffmpeg/ffprobe command, raising FFmpegError with stderr on failure."""
    log.debug("running ffmpeg", cmd=" ".join(args))
    try:
        proc = subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"ffmpeg timed out after {timeout}s: {' '.join(args)}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise FFmpegError(f"ffmpeg failed (rc={proc.returncode}): {stderr}")
    return proc


@dataclass(frozen=True)
class ProbeResult:
    duration: float
    fps: float
    width: int
    height: int
    frame_count: int
    has_audio: bool


def probe_video(path: str | Path) -> ProbeResult:
    """Extract duration/fps/dimensions/audio-presence via ffprobe."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    ensure_ffmpeg_available()
    proc = run_ffmpeg(
        [
            "ffprobe", "-v", "error",
            "-show_format", "-show_streams",
            "-of", "json", str(path),
        ]
    )
    info = json.loads(proc.stdout.decode("utf-8"))
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FFmpegError(f"No video stream found in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    fps = _parse_rate(video.get("avg_frame_rate") or "") or _parse_rate(
        video.get("r_frame_rate") or ""
    )
    if not fps:
        raise FFmpegError(f"Could not determine fps for {path}")

    duration = _parse_float(video.get("duration")) or _parse_float(
        info.get("format", {}).get("duration")
    )
    if not duration:
        raise FFmpegError(f"Could not determine duration for {path}")

    frame_count = int(video.get("nb_frames") or 0) or int(round(duration * fps))
    return ProbeResult(
        duration=float(duration),
        fps=float(fps),
        width=int(video["width"]),
        height=int(video["height"]),
        frame_count=frame_count,
        has_audio=has_audio,
    )


def _parse_rate(rate: str) -> float | None:
    try:
        value = float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _parse_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def extract_thumbnails(
    video_path: str | Path,
    out_dir: str | Path,
    every_seconds: float,
    width: int,
) -> list[Path]:
    """Write ``thumb_0001.jpg`` style thumbnails every N seconds; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "thumb_%04d.jpg"
    run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-vf", f"fps=1/{every_seconds},scale={width}:-2",
            "-q:v", "4",
            str(pattern),
        ]
    )
    thumbs = sorted(out_dir.glob("thumb_*.jpg"))
    log.info("thumbnails extracted", count=len(thumbs), dir=str(out_dir))
    return thumbs


def extract_frame(
    video_path: str | Path, t: float, out_path: str | Path
) -> Path:
    """Extract the single frame nearest to ``t`` seconds as a JPEG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, t):.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(out_path),
        ]
    )
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise FFmpegError(f"No frame could be extracted at t={t:.2f}s from {video_path}")
    return out_path


def extract_audio_wav(
    video_path: str | Path, out_wav: str | Path, sample_rate: int
) -> Path | None:
    """Decode the audio track to mono PCM wav. Returns None if the video has no audio."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_ffmpeg(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-f", "wav", str(out_wav),
            ]
        )
    except FFmpegError as exc:
        log.warning("audio extraction failed (video may have no audio)", error=str(exc))
        return None
    if not out_wav.is_file() or out_wav.stat().st_size == 0:
        return None
    return out_wav
