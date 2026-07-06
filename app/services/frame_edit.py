"""AI-edited segment previews — Qwen Image Edit via a Hugging Face Space.

For every suggested segment we extract one keyframe at its *key moment*
(the strongest-motion second, stored during analysis) and send it to a
Gradio Space running Qwen-Image-Edit (default:
``Gavss/Qwen-Image-Edit-2509-LoRAs-Fast``) with a fixed edit prompt
("Change the hair to pink."). The edited image is saved next to the
keyframe and shown in the UI as an additional preview for the segment.

Like the other integrations this is best-effort: a missing
``gradio_client``, no network access, or a Space error mark the segment
with ``preview_error`` and the pipeline carries on. The keyframe itself is
still extracted locally so the UI can at least show the raw key moment.

Set ``HF_TOKEN`` in the environment if the Space requires authentication.
"""

from __future__ import annotations

import inspect
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from app.models import db
from app.settings import FrameEditConfig, get_settings
from app.utils.ffmpeg import extract_frame
from app.utils.logging import get_logger

log = get_logger(__name__)

try:
    from gradio_client import Client, handle_file

    _GRADIO_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    Client = None  # type: ignore[assignment,misc]
    handle_file = None  # type: ignore[assignment]
    _GRADIO_AVAILABLE = False

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


class FrameEditError(RuntimeError):
    """Raised when the image-edit Space call fails or returns no image."""


def frame_edit_available() -> bool:
    return _GRADIO_AVAILABLE


def flash_window(
    key_moment: float | None,
    segment_start: float,
    clip_duration: float,
    flash_seconds: float,
) -> tuple[float, float] | None:
    """Clip-relative [start, end) interval for the edited-keyframe flash.

    Centred on the segment's key moment (falls back to the clip middle when
    it is unknown), clamped so the whole flash stays inside the clip.
    Returns None when the flash cannot fit or is disabled (length <= 0).
    """
    if flash_seconds <= 0.0 or clip_duration <= flash_seconds:
        return None
    if key_moment is None:
        t = clip_duration / 2.0
    else:
        t = key_moment - segment_start
    start = min(max(t - flash_seconds / 2.0, 0.0), clip_duration - flash_seconds)
    return start, start + flash_seconds


def first_image_path(result: Any) -> str | None:
    """Find the first local image file in a Gradio predict() result.

    Depending on the Space's output components the result may be a plain
    path string, a FileData-style dict, or (nested) lists/tuples of either
    (e.g. a gallery plus a seed value).
    """
    if isinstance(result, str):
        if result.lower().endswith(_IMAGE_SUFFIXES) and Path(result).is_file():
            return result
        return None
    if isinstance(result, dict):
        for key in ("image", "path", "url", "value"):
            if key in result:
                found = first_image_path(result[key])
                if found:
                    return found
        return None
    if isinstance(result, (list, tuple)):
        for item in result:
            found = first_image_path(item)
            if found:
                return found
    return None


def _make_client(cfg: FrameEditConfig) -> Any:
    """Construct a gradio_client.Client across library versions.

    The auth kwarg was renamed over gradio_client releases (``hf_token`` →
    ``token``) and ``verbose`` was dropped, so pass only kwargs the installed
    version actually accepts.
    """
    accepted = inspect.signature(Client.__init__).parameters
    kwargs: dict[str, Any] = {}
    token = os.environ.get("HF_TOKEN") or None
    if token:
        for name in ("hf_token", "token"):
            if name in accepted:
                kwargs[name] = token
                break
        else:
            log.warning("installed gradio_client has no token parameter; ignoring HF_TOKEN")
    if "verbose" in accepted:
        kwargs["verbose"] = False
    return Client(cfg.space, **kwargs)


def edit_frame(image_path: str | Path, out_path: str | Path, cfg: FrameEditConfig) -> Path:
    """Send one frame to the Qwen Edit Space and save the edited image."""
    if not _GRADIO_AVAILABLE:
        raise FrameEditError(
            "gradio_client is not installed — `pip install gradio_client`"
        )
    client = _make_client(cfg)
    kwargs: dict[str, Any] = {
        cfg.image_param: handle_file(str(image_path)),
        cfg.prompt_param: cfg.prompt,
        **cfg.extra_params,
    }
    job = client.submit(api_name=cfg.api_name, **kwargs)
    result = job.result(timeout=cfg.timeout_seconds)

    edited = first_image_path(result)
    if edited is None:
        raise FrameEditError(f"Space returned no image (result type: {type(result).__name__})")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(edited, out_path)
    return out_path


def generate_segment_previews(
    video_id: int,
    force: bool = False,
    progress_cb: Callable[[float], None] | None = None,
) -> list[dict[str, Any]]:
    """Extract a keyframe per segment and create its AI-edited preview.

    Never raises for individual segments — failures land in
    ``segments.preview_error``. Returns the refreshed segment rows.
    """
    video = db.get_video(video_id)
    if video is None:
        raise ValueError(f"Unknown video id: {video_id}")
    segments = db.list_segments(video_id)
    if not segments:
        log.warning("no segments to preview; run analysis first", video_id=video_id)
        return []

    settings = get_settings()
    cfg = settings.frame_edit
    out_dir = settings.paths.data_dir / "previews" / f"video_{video_id}"

    for i, seg in enumerate(segments):
        done = (
            seg.get("edited_frame_path")
            and Path(seg["edited_frame_path"]).is_file()
        )
        if done and not force:
            continue

        # 1. keyframe at the key moment (fallback: segment midpoint)
        t = seg.get("key_moment")
        if t is None:
            t = (seg["start_time"] + seg["end_time"]) / 2.0
        t = min(max(t, seg["start_time"]), max(seg["start_time"], seg["end_time"] - 0.1))
        keyframe = out_dir / f"segment_{seg['id']}_keyframe.jpg"
        try:
            extract_frame(video["path"], t, keyframe)
        except Exception as exc:
            db.update_segment_preview(seg["id"], preview_error=f"keyframe: {exc}")
            log.warning("keyframe extraction failed", segment_id=seg["id"], error=str(exc))
            continue
        db.update_segment_preview(seg["id"], keyframe_path=str(keyframe))

        # 2. AI edit via the Qwen Space
        edited = out_dir / f"segment_{seg['id']}_edited.png"
        try:
            edit_frame(keyframe, edited, cfg)
        except Exception as exc:
            db.update_segment_preview(seg["id"], preview_error=str(exc))
            log.warning(
                "AI preview failed; keeping raw keyframe",
                segment_id=seg["id"], error=str(exc),
            )
        else:
            db.update_segment_preview(
                seg["id"], edited_frame_path=str(edited), preview_error=None
            )
            log.info("AI preview created", segment_id=seg["id"], path=str(edited))
        if progress_cb is not None:
            progress_cb((i + 1) / len(segments))

    return db.list_segments(video_id)
