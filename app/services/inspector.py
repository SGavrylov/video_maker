"""Stage 1 — Video inspection.

Extracts duration / fps / dimensions / audio availability / frame count via
ffprobe, writes thumbnail frames every N seconds, and stores everything in
SQLite.
"""

from __future__ import annotations

from pathlib import Path

from app.models import db
from app.settings import get_settings
from app.utils.ffmpeg import extract_thumbnails, probe_video
from app.utils.logging import get_logger
from app.utils.naming import sanitize_stem

log = get_logger(__name__)


def inspect_video(path: str | Path) -> dict:
    """Probe a video, extract thumbnails, persist metadata; returns the video row."""
    settings = get_settings()
    path = Path(path).resolve()
    log.info("inspecting video", path=str(path))

    probe = probe_video(path)

    thumbs_dir = (
        settings.paths.data_dir
        / settings.paths.thumbnails_dirname
        / sanitize_stem(path.stem)
    )
    try:
        extract_thumbnails(
            path,
            thumbs_dir,
            every_seconds=settings.inspection.thumbnail_every_seconds,
            width=settings.inspection.thumbnail_width,
        )
    except Exception as exc:  # thumbnails are non-critical
        log.warning("thumbnail extraction failed", error=str(exc))
        thumbs_dir = None  # type: ignore[assignment]

    video_id = db.upsert_video(
        path=str(path),
        filename=path.name,
        duration=probe.duration,
        fps=probe.fps,
        width=probe.width,
        height=probe.height,
        frame_count=probe.frame_count,
        has_audio=probe.has_audio,
        thumbnails_dir=str(thumbs_dir) if thumbs_dir else None,
    )
    log.info(
        "video inspected",
        video_id=video_id,
        duration=round(probe.duration, 2),
        fps=round(probe.fps, 3),
        resolution=f"{probe.width}x{probe.height}",
        has_audio=probe.has_audio,
    )
    video = db.get_video(video_id)
    assert video is not None
    return video


def thumbnail_for_time(video: dict, t: float) -> Path | None:
    """Return the thumbnail file closest to time ``t`` (seconds), if any."""
    settings = get_settings()
    thumbs_dir = video.get("thumbnails_dir")
    if not thumbs_dir:
        return None
    every = settings.inspection.thumbnail_every_seconds
    thumbs = sorted(Path(thumbs_dir).glob("thumb_*.jpg"))
    if not thumbs:
        return None
    # ffmpeg fps=1/N emits frame k at roughly t = (k - 0.5) * N
    index = min(len(thumbs) - 1, max(0, int(round(t / every))))
    return thumbs[index]
