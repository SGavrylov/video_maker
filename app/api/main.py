"""FastAPI backend.

Run with::

    uvicorn app.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import __version__
from app.models import db
from app.models.schemas import (
    RenderInfo,
    RenderRequest,
    SegmentInfo,
    TEXT_TEMPLATES,
    TranscriptInfo,
    VideoInfo,
)
from app.services.inspector import inspect_video, thumbnail_for_time
from app.services.transcription import whisper_available
from app.settings import get_settings
from app.utils.logging import configure_logging, get_logger
from app.utils.naming import sanitize_stem
from app.workers.queue import (
    enqueue_analysis,
    enqueue_previews,
    enqueue_render,
    enqueue_transcription,
)

settings = get_settings()
configure_logging(settings.logging.level, settings.logging.json_logs)
log = get_logger(__name__)

app = FastAPI(title="dance_shorts_pipeline", version=__version__)


class RegisterVideoRequest(BaseModel):
    path: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/templates")
def templates() -> dict[str, str]:
    return TEXT_TEMPLATES


# ---------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------

@app.post("/videos/upload", response_model=VideoInfo)
async def upload_video(file: UploadFile) -> VideoInfo:
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    dest_dir = settings.paths.data_dir / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (sanitize_stem(Path(file.filename).stem) + Path(file.filename).suffix)
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    log.info("video uploaded", dest=str(dest))
    try:
        return VideoInfo.model_validate(inspect_video(dest))
    except Exception as exc:
        raise HTTPException(422, f"Could not inspect uploaded file: {exc}") from exc


@app.post("/videos/register", response_model=VideoInfo)
def register_video(req: RegisterVideoRequest) -> VideoInfo:
    """Inspect a video that already exists on the local filesystem."""
    try:
        return VideoInfo.model_validate(inspect_video(req.path))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, f"Could not inspect file: {exc}") from exc


@app.get("/videos", response_model=list[VideoInfo])
def list_videos() -> list[VideoInfo]:
    return [VideoInfo.model_validate(v) for v in db.list_videos()]


@app.get("/videos/{video_id}", response_model=VideoInfo)
def get_video(video_id: int) -> VideoInfo:
    video = db.get_video(video_id)
    if video is None:
        raise HTTPException(404, "Video not found")
    return VideoInfo.model_validate(video)


@app.post("/videos/{video_id}/analyze", response_model=VideoInfo)
def analyze(video_id: int) -> VideoInfo:
    video = db.get_video(video_id)
    if video is None:
        raise HTTPException(404, "Video not found")
    if video["status"] == "analyzing":
        raise HTTPException(409, "Analysis already running")
    db.set_video_status(video_id, "analyzing")
    enqueue_analysis(video_id)
    if settings.frame_edit.enabled_in_analysis:
        # single worker thread -> runs right after the analysis job
        enqueue_previews(video_id)
    refreshed = db.get_video(video_id)
    assert refreshed is not None
    return VideoInfo.model_validate(refreshed)


@app.get("/videos/{video_id}/segments", response_model=list[SegmentInfo])
def segments(video_id: int) -> list[SegmentInfo]:
    if db.get_video(video_id) is None:
        raise HTTPException(404, "Video not found")
    return [SegmentInfo.model_validate(s) for s in db.list_segments(video_id)]


@app.post("/videos/{video_id}/transcribe")
def transcribe(video_id: int, force: bool = False) -> dict[str, str]:
    """Queue Whisper transcription; poll GET /videos/{id}/transcript for the result."""
    video = db.get_video(video_id)
    if video is None:
        raise HTTPException(404, "Video not found")
    if not whisper_available():
        raise HTTPException(501, "faster-whisper is not installed on the server")
    if not video["has_audio"]:
        raise HTTPException(422, "Video has no audio track")
    enqueue_transcription(video_id, force=force)
    return {"status": "queued"}


@app.get("/videos/{video_id}/transcript", response_model=TranscriptInfo)
def transcript(video_id: int) -> TranscriptInfo:
    if db.get_video(video_id) is None:
        raise HTTPException(404, "Video not found")
    row = db.get_transcript(video_id)
    if row is None:
        raise HTTPException(404, "No transcript yet — POST /videos/{id}/transcribe first")
    return TranscriptInfo.model_validate(row)


@app.post("/videos/{video_id}/previews")
def previews(video_id: int, force: bool = False) -> dict[str, str]:
    """Queue keyframe extraction + AI-edited previews for all segments."""
    if db.get_video(video_id) is None:
        raise HTTPException(404, "Video not found")
    if not db.list_segments(video_id):
        raise HTTPException(409, "No segments yet — run analysis first")
    enqueue_previews(video_id, force=force)
    return {"status": "queued"}


@app.get("/segments/{segment_id}/preview")
def segment_preview(segment_id: int, kind: str = "edited") -> FileResponse:
    """Serve a segment's keyframe (`kind=keyframe`) or AI-edited preview."""
    segment = db.get_segment(segment_id)
    if segment is None:
        raise HTTPException(404, "Segment not found")
    if kind not in ("edited", "keyframe"):
        raise HTTPException(422, "kind must be 'edited' or 'keyframe'")
    path_value = segment.get("edited_frame_path" if kind == "edited" else "keyframe_path")
    if not path_value:
        raise HTTPException(404, f"No {kind} preview for this segment yet")
    path = Path(path_value)
    if not path.is_file():
        raise HTTPException(410, "Preview file no longer exists")
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


@app.get("/videos/{video_id}/thumbnail")
def thumbnail(video_id: int, t: float = 0.0) -> FileResponse:
    video = db.get_video(video_id)
    if video is None:
        raise HTTPException(404, "Video not found")
    thumb = thumbnail_for_time(video, t)
    if thumb is None:
        raise HTTPException(404, "No thumbnail available")
    return FileResponse(thumb, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Renders
# ---------------------------------------------------------------------------

@app.post("/renders", response_model=RenderInfo)
def create_render(req: RenderRequest) -> RenderInfo:
    if db.get_video(req.video_id) is None:
        raise HTTPException(404, "Video not found")
    segment = db.get_segment(req.segment_id)
    if segment is None or segment["video_id"] != req.video_id:
        raise HTTPException(404, "Segment not found for this video")
    render_id = db.create_render(
        video_id=req.video_id,
        segment_id=req.segment_id,
        crop_mode=req.crop_mode.value,
        overlay=req.overlay.model_dump() if req.overlay else None,
        zoom=req.zoom.model_dump() if req.zoom and req.zoom.enabled else None,
        subtitles=req.subtitles.model_dump() if req.subtitles and req.subtitles.enabled else None,
        output_width=req.output_width,
        output_height=req.output_height,
    )
    enqueue_render(render_id)
    render = db.get_render(render_id)
    assert render is not None
    return RenderInfo.model_validate(render)


@app.get("/renders", response_model=list[RenderInfo])
def list_renders(video_id: int | None = None) -> list[RenderInfo]:
    return [RenderInfo.model_validate(r) for r in db.list_renders(video_id)]


@app.get("/renders/{render_id}", response_model=RenderInfo)
def get_render(render_id: int) -> RenderInfo:
    render = db.get_render(render_id)
    if render is None:
        raise HTTPException(404, "Render not found")
    return RenderInfo.model_validate(render)


@app.get("/renders/{render_id}/file")
def render_file(render_id: int) -> FileResponse:
    render = db.get_render(render_id)
    if render is None:
        raise HTTPException(404, "Render not found")
    if render["status"] != "done" or not render.get("output_path"):
        raise HTTPException(409, f"Render not finished (status={render['status']})")
    path = Path(render["output_path"])
    if not path.is_file():
        raise HTTPException(410, "Output file no longer exists")
    return FileResponse(path, media_type="video/mp4", filename=path.name)
