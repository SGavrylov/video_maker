"""Upload abstraction — MVP does *not* publish anywhere automatically.

The pipeline talks to :class:`VideoUploader` only, so swapping the local
exporter for a real YouTube Data API uploader later is a one-line change.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class UploadRequest:
    video_path: Path
    title: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    privacy: str = "private"          # private|unlisted|public
    scheduled_publish_at: str | None = None  # ISO-8601, future YouTube scheduling


@dataclass(frozen=True)
class UploadResult:
    success: bool
    platform: str
    remote_id: str | None = None
    url: str | None = None
    detail: str = ""


class VideoUploader(ABC):
    """Interface every publishing backend must implement."""

    @abstractmethod
    def upload(self, request: UploadRequest) -> UploadResult:
        """Publish one rendered short; must never raise for expected failures."""


class LocalExportUploader(VideoUploader):
    """MVP 'uploader': writes a publish-ready metadata JSON next to the MP4.

    This is the real behaviour for the MVP (no network); the JSON contains
    everything a future YouTube uploader needs.
    """

    def upload(self, request: UploadRequest) -> UploadResult:
        if not request.video_path.is_file():
            return UploadResult(
                success=False, platform="local", detail=f"File not found: {request.video_path}"
            )
        metadata = {
            "title": request.title,
            "description": request.description,
            "tags": request.tags,
            "privacy": request.privacy,
            "scheduled_publish_at": request.scheduled_publish_at,
            "video_file": request.video_path.name,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
        sidecar = request.video_path.with_suffix(".upload.json")
        sidecar.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("upload metadata exported", sidecar=str(sidecar))
        return UploadResult(success=True, platform="local", url=str(sidecar))


class YouTubeUploader(VideoUploader):
    """PLACEHOLDER — future YouTube Data API v3 integration (see roadmap).

    Intentionally not implemented in the MVP: the MVP must never publish
    automatically. Implementation will use google-api-python-client with
    OAuth2 and ``videos.insert`` (category 24, #Shorts).
    """

    def upload(self, request: UploadRequest) -> UploadResult:  # pragma: no cover
        raise NotImplementedError(
            "YouTube upload is deliberately out of scope for the MVP. "
            "Use LocalExportUploader; see ROADMAP.md."
        )


def get_uploader(platform: str = "local") -> VideoUploader:
    if platform == "local":
        return LocalExportUploader()
    if platform == "youtube":
        return YouTubeUploader()
    raise ValueError(f"Unknown upload platform: {platform}")
