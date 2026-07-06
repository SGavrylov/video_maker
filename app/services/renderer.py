"""Stage 6 — rendering selected segments into vertical 1080x1920 MP4s.

Two passes over the *segment only* (never the whole file):

1. Tracking pass — sample MediaPipe Pose every Nth frame and frame-diff
   motion per second, producing the smoothed dancer-following crop track and
   the best-moment zoom event.
2. Render pass — crop/zoom/resize each frame with OpenCV and pipe raw frames
   into FFmpeg, which burns the text overlay, muxes the original audio and
   encodes H.264/AAC optimised for YouTube Shorts.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.models import db
from app.models.schemas import OverlaySettings, SubtitleSettings, ZoomSettings
from app.services import crop as crop_math
from app.services import subtitles as subtitles_svc
from app.services.frame_edit import flash_window
from app.services.overlay import build_drawtext_filter
from app.services.pose import PoseTracker
from app.services.transcription import transcript_from_row
from app.settings import ZoomConfig, get_settings
from app.utils.ffmpeg import ensure_ffmpeg_available
from app.utils.logging import get_logger
from app.utils.naming import output_filename

log = get_logger(__name__)


class RenderError(RuntimeError):
    """Raised when rendering a segment fails."""


@dataclass
class _TrackingResult:
    crop_track: list[crop_math.CropWindow]
    motion_per_second: np.ndarray
    pose_hit_rate: float


def render_segment(render_id: int, progress_cb: Callable[[float], None] | None = None) -> dict:
    """Execute a queued render job end-to-end; returns the final render row."""
    render = db.get_render(render_id)
    if render is None:
        raise ValueError(f"Unknown render id: {render_id}")
    segment = db.get_segment(render["segment_id"])
    video = db.get_video(render["video_id"])
    if segment is None or video is None:
        raise ValueError("Render references a missing segment or video")

    ensure_ffmpeg_available()
    settings = get_settings()
    started = time.monotonic()
    db.update_render(render_id, status="running", progress=0.0)

    def _progress(fraction: float) -> None:
        db.update_render(render_id, progress=round(fraction, 3))
        if progress_cb is not None:
            progress_cb(fraction)

    try:
        out_dir = settings.paths.outputs_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        segment_index = _segment_ordinal(render["video_id"], render["segment_id"])
        out_path = out_dir / output_filename(
            video["path"], segment_index, segment["start_time"]
        )

        tracking = _tracking_pass(video, segment, render["crop_mode"], _progress)
        _render_pass(video, segment, render, tracking, out_path, _progress)

        elapsed = time.monotonic() - started
        db.update_render(
            render_id,
            status="done",
            progress=1.0,
            output_path=str(out_path),
            render_seconds=round(elapsed, 2),
        )
        log.info(
            "render complete",
            render_id=render_id,
            output=str(out_path),
            seconds=round(elapsed, 1),
            pose_hit_rate=round(tracking.pose_hit_rate, 2),
        )
    except Exception as exc:
        db.update_render(
            render_id,
            status="failed",
            error=str(exc),
            render_seconds=round(time.monotonic() - started, 2),
        )
        log.error("render failed", render_id=render_id, error=str(exc))
        raise

    result = db.get_render(render_id)
    assert result is not None
    return result


def _segment_ordinal(video_id: int, segment_id: int) -> int:
    """1-based position of the segment in the video's candidate list (by id)."""
    segments = sorted(db.list_segments(video_id), key=lambda s: s["id"])
    for i, seg in enumerate(segments, start=1):
        if seg["id"] == segment_id:
            return i
    return 1


# ---------------------------------------------------------------------------
# Pass 1 — dancer tracking
# ---------------------------------------------------------------------------

def _tracking_pass(
    video: dict,
    segment: dict,
    crop_mode: str,
    progress: Callable[[float], None],
) -> _TrackingResult:
    settings = get_settings()
    fps: float = video["fps"]
    src_w, src_h = int(video["width"]), int(video["height"])
    start_frame = int(round(segment["start_time"] * fps))
    n_frames = max(1, int(round(segment["duration"] * fps)))
    stride = max(1, settings.crop.render_pose_stride)

    cap = cv2.VideoCapture(video["path"])
    if not cap.isOpened():
        raise RenderError(f"OpenCV could not open video: {video['path']}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    sampled: list[tuple[int, tuple[float, float]]] = []
    n_seconds = max(1, int(np.ceil(segment["duration"])))
    motion_sum = np.zeros(n_seconds)
    motion_count = np.zeros(n_seconds)
    prev_small: np.ndarray | None = None
    pose_attempts = 0

    with PoseTracker() as tracker:
        for i in range(n_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(frame, (160, max(2, int(160 * src_h / src_w))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_small is not None:
                diff = cv2.absdiff(gray, prev_small)
                second = min(n_seconds - 1, int(i / fps))
                motion_sum[second] += float(diff.mean())
                motion_count[second] += 1.0
            prev_small = gray

            if i % stride == 0:
                pose_attempts += 1
                obs = tracker.process(frame)
                if obs.detected:
                    sampled.append((i, (obs.cx * src_w, obs.cy * src_h)))
            if i % 60 == 0:
                progress(0.4 * i / n_frames)

    cap.release()

    hit_rate = len(sampled) / pose_attempts if pose_attempts else 0.0
    if hit_rate < 0.05:
        log.warning(
            "dancer rarely/never detected; falling back to centred static crop",
            hit_rate=round(hit_rate, 3),
        )

    hold_frames = max(1, int(round(settings.crop.hold_last_position_seconds * fps)))
    raw_centers = crop_math.interpolate_centers(
        sampled, n_frames, max_gap=hold_frames
    )
    crop_track = crop_math.build_crop_track(
        raw_centers, src_w, src_h, crop_mode, fps, settings.crop
    )
    motion = np.divide(
        motion_sum, motion_count, out=np.zeros_like(motion_sum), where=motion_count > 0
    )
    return _TrackingResult(
        crop_track=crop_track, motion_per_second=motion, pose_hit_rate=hit_rate
    )


# ---------------------------------------------------------------------------
# Pass 2 — crop, zoom, encode
# ---------------------------------------------------------------------------

def _render_pass(
    video: dict,
    segment: dict,
    render: dict,
    tracking: _TrackingResult,
    out_path: Path,
    progress: Callable[[float], None],
) -> None:
    settings = get_settings()
    fps: float = video["fps"]
    src_w, src_h = int(video["width"]), int(video["height"])
    out_w = int(render.get("output_width") or settings.render.output_width)
    out_h = int(render.get("output_height") or settings.render.output_height)
    start_frame = int(round(segment["start_time"] * fps))
    n_frames = len(tracking.crop_track)
    duration = n_frames / fps

    zoom_cfg = _zoom_config(render.get("zoom"), settings.zoom)
    zoom_start: float | None = None
    if zoom_cfg is not None:
        zoom_start = crop_math.pick_zoom_moment(
            tracking.motion_per_second, 0.0, duration, zoom_cfg
        )
        log.info("zoom event planned", at=round(zoom_start, 2), scale=zoom_cfg.max_scale)

    with tempfile.TemporaryDirectory(prefix="dsp_render_") as tmp:
        filters: list[str] = []
        if render.get("overlay"):
            overlay = OverlaySettings.model_validate(render["overlay"])
            textfile = Path(tmp) / "overlay.txt"
            textfile.write_text(overlay.text, encoding="utf-8")
            filters.append(
                build_drawtext_filter(overlay, duration, out_h, settings.overlay, textfile)
            )
        subtitle_filter = _subtitles_filter(video, segment, render, out_w, out_h, Path(tmp))
        if subtitle_filter:
            filters.append(subtitle_filter)
        filter_expr = ",".join(filters) if filters else None

        cmd = _ffmpeg_command(
            video, segment, out_path, out_w, out_h, fps, duration, filter_expr, settings
        )
        log.debug("starting encoder", cmd=" ".join(cmd))
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        assert proc.stdin is not None

        flash = _flash_frame(segment, duration, src_w, src_h)

        cap = cv2.VideoCapture(video["path"])
        if not cap.isOpened():
            proc.kill()
            raise RenderError(f"OpenCV could not open video: {video['path']}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames_written = 0
        try:
            for i in range(n_frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                # Substitute the source frame with the edited keyframe during
                # the flash; it then goes through the exact same crop/zoom
                # pipeline as its neighbours, so the geometry matches.
                if flash is not None and flash[1] <= i / fps < flash[2]:
                    frame = flash[0]
                window = tracking.crop_track[i]
                if zoom_cfg is not None and zoom_start is not None:
                    scale = crop_math.zoom_scale_at(i / fps, zoom_start, zoom_cfg)
                    window = crop_math.apply_zoom(window, scale, src_w, src_h)
                cropped = frame[
                    window.y : window.y + window.height,
                    window.x : window.x + window.width,
                ]
                resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                proc.stdin.write(resized.tobytes())
                frames_written += 1
                if i % 60 == 0:
                    progress(0.4 + 0.55 * i / n_frames)
        except BrokenPipeError as exc:
            stderr = proc.stderr.read().decode("utf-8", errors="replace")[-2000:] if proc.stderr else ""
            raise RenderError(f"FFmpeg pipe closed early: {stderr}") from exc
        finally:
            cap.release()
            proc.stdin.close()

        rc = proc.wait()
        if rc != 0:
            stderr = proc.stderr.read().decode("utf-8", errors="replace")[-2000:] if proc.stderr else ""
            raise RenderError(f"FFmpeg encoding failed (rc={rc}): {stderr}")
        if frames_written == 0:
            raise RenderError("No frames were written (segment outside video bounds?)")
        log.info("encoded", frames=frames_written, output=str(out_path))


def _flash_frame(
    segment: dict, duration: float, src_w: int, src_h: int
) -> tuple[np.ndarray, float, float] | None:
    """Edited keyframe as a source-resolution frame + its clip-relative interval.

    When the segment has an AI-edited keyframe, it replaces the source frame
    for ~0.1 s at the segment's key moment (config: ``frame_edit``) and is
    cropped/zoomed exactly like the surrounding frames. The image is brought
    to source resolution first (the Space may return a rescaled variant of
    the same aspect ratio).
    """
    cfg = get_settings().frame_edit
    if not cfg.insert_flash:
        return None
    path = segment.get("edited_frame_path")
    if not path or not Path(path).is_file():
        return None
    interval = flash_window(
        segment.get("key_moment"), segment["start_time"], duration,
        cfg.flash_duration_seconds,
    )
    if interval is None:
        return None
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        log.warning("edited keyframe could not be read; skipping flash", path=path)
        return None
    if image.shape[1] != src_w or image.shape[0] != src_h:
        image = cv2.resize(image, (src_w, src_h), interpolation=cv2.INTER_LINEAR)
    log.info(
        "edited-keyframe flash planned",
        at=round(interval[0], 2), seconds=round(interval[1] - interval[0], 2),
    )
    return image, interval[0], interval[1]


def _subtitles_filter(
    video: dict,
    segment: dict,
    render: dict,
    out_w: int,
    out_h: int,
    tmp_dir: Path,
) -> str | None:
    """Build the FFmpeg ``subtitles`` filter for word-level captions, if any.

    Requires a stored Whisper transcript for the video; when it is missing
    (or the segment contains no speech) the render proceeds without captions.
    """
    if not render.get("subtitles"):
        return None
    sub_settings = SubtitleSettings.model_validate(render["subtitles"])
    if not sub_settings.enabled:
        return None

    row = db.get_transcript(video["id"])
    if row is None:
        log.warning(
            "subtitles requested but no transcript exists; run `transcribe` first",
            video_id=video["id"],
        )
        return None
    transcript = transcript_from_row(row)

    cfg = get_settings().subtitles.model_copy()
    if sub_settings.font_size is not None:
        cfg.font_size = sub_settings.font_size
    if sub_settings.max_words_per_caption is not None:
        cfg.max_words_per_caption = sub_settings.max_words_per_caption

    ass_doc = subtitles_svc.build_segment_subtitles(
        transcript, segment["start_time"], segment["end_time"], out_w, out_h, cfg
    )
    if ass_doc is None:
        log.info("no speech inside this segment; skipping captions")
        return None
    ass_path = tmp_dir / "captions.ass"
    ass_path.write_text(ass_doc, encoding="utf-8")
    escaped = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"subtitles=filename='{escaped}'"


def _zoom_config(zoom: dict | None, defaults: ZoomConfig) -> ZoomConfig | None:
    """Merge per-render zoom settings with config defaults; None = disabled."""
    if zoom is None:
        return None
    parsed = ZoomSettings.model_validate(zoom)
    if not parsed.enabled:
        return None
    return ZoomConfig(
        enabled_by_default=True,
        duration_seconds=parsed.duration,
        max_scale=parsed.max_scale,
        edge_margin_seconds=defaults.edge_margin_seconds,
    )


def _ffmpeg_command(
    video: dict,
    segment: dict,
    out_path: Path,
    out_w: int,
    out_h: int,
    fps: float,
    duration: float,
    filter_expr: str | None,
    settings,  # Settings
) -> list[str]:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        # input 0: raw cropped frames from OpenCV
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        # input 1: the original file, seeked to the segment (audio source)
        "-ss", f"{segment['start_time']:.3f}", "-t", f"{duration:.3f}",
        "-i", video["path"],
    ]
    if filter_expr:
        cmd += ["-filter_complex", f"[0:v]{filter_expr}[v]", "-map", "[v]"]
    else:
        cmd += ["-map", "0:v"]
    cmd += ["-map", "1:a?"]
    cmd += [
        "-c:v", settings.render.video_codec,
        "-preset", settings.render.preset,
        "-crf", str(settings.render.crf),
        "-pix_fmt", settings.render.pixel_format,
        "-c:a", "aac", "-b:a", settings.render.audio_bitrate,
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    return cmd
