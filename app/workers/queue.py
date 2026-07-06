"""In-process job queue for analysis and render jobs.

A single worker thread executes jobs sequentially (video analysis and
rendering are CPU-heavy; parallelism would thrash).  Job state lives in
SQLite (``videos.status`` / ``renders.status``), so the UI can poll it and
state survives restarts.  A future cloud queue (see roadmap) replaces this
module behind the same two functions.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from app.services.frame_edit import generate_segment_previews
from app.services.renderer import render_segment
from app.services.segmenter import analyze_video
from app.services.transcription import transcribe_and_store
from app.utils.logging import get_logger

log = get_logger(__name__)

_executor: ThreadPoolExecutor | None = None
_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsp-worker")
        return _executor


def enqueue_analysis(video_id: int) -> Future:
    """Queue Stage-2 analysis; status is tracked on the videos row."""
    log.info("analysis queued", video_id=video_id)
    return _get_executor().submit(_safe, analyze_video, video_id)


def enqueue_transcription(video_id: int, force: bool = False) -> Future:
    """Queue Whisper transcription; the result lands in the transcripts table."""
    log.info("transcription queued", video_id=video_id)
    return _get_executor().submit(_safe, transcribe_and_store, video_id, force)


def enqueue_previews(video_id: int, force: bool = False) -> Future:
    """Queue keyframe extraction + AI-edited previews for a video's segments."""
    log.info("segment previews queued", video_id=video_id)
    return _get_executor().submit(_safe, generate_segment_previews, video_id, force)


def enqueue_render(render_id: int) -> Future:
    """Queue a render; status/progress are tracked on the renders row."""
    log.info("render queued", render_id=render_id)
    return _get_executor().submit(_safe, render_segment, render_id)


def _safe(fn, *args):  # noqa: ANN001, ANN002 - generic passthrough
    try:
        return fn(*args)
    except Exception:
        # Failures are already persisted to SQLite by the services;
        # log here so background errors are never silent.
        log.exception("background job failed", job=getattr(fn, "__name__", str(fn)))
        return None


def shutdown(wait: bool = True) -> None:
    global _executor
    with _lock:
        if _executor is not None:
            _executor.shutdown(wait=wait)
            _executor = None
