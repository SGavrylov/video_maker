"""Command-line interface.

Examples::

    python -m app.cli inspect input_video.mp4
    python -m app.cli analyze input_video.mp4
    python -m app.cli segments input_video.mp4
    python -m app.cli render input_video.mp4 --segment-id 3 --text-template best_part
    python -m app.cli run input_video.mp4 --top 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.models import db
from app.models.schemas import (
    CropMode,
    OverlaySettings,
    SubtitleSettings,
    TextPosition,
    TEXT_TEMPLATES,
    ZoomSettings,
)
from app.services.frame_edit import frame_edit_available, generate_segment_previews
from app.services.inspector import inspect_video
from app.services.renderer import render_segment
from app.services.segmenter import analyze_video
from app.services.transcription import transcribe_and_store, whisper_available
from app.settings import get_settings
from app.utils.logging import configure_logging, get_logger
from app.utils.timecode import seconds_to_hhmmss

log = get_logger(__name__)


def _ensure_video(path: str) -> dict:
    """Inspect the video if it isn't in the DB yet; return the video row."""
    resolved = str(Path(path).resolve())
    video = db.get_video_by_path(resolved)
    if video is None:
        video = inspect_video(resolved)
    return video


def cmd_inspect(args: argparse.Namespace) -> int:
    video = inspect_video(args.video)
    print(f"video_id     : {video['id']}")
    print(f"file         : {video['path']}")
    print(f"duration     : {seconds_to_hhmmss(video['duration'])} ({video['duration']:.1f}s)")
    print(f"fps          : {video['fps']:.3f}")
    print(f"resolution   : {video['width']}x{video['height']}")
    print(f"frames       : {video['frame_count']}")
    print(f"audio        : {'yes' if video['has_audio'] else 'no'}")
    print(f"thumbnails   : {video['thumbnails_dir'] or '-'}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    video = _ensure_video(args.video)
    print(f"Analyzing video {video['id']} ({video['duration']:.0f}s)... this can take a while.")
    segments = analyze_video(video["id"], progress_cb=_print_progress)
    print()
    _print_segments(segments)
    _maybe_generate_previews(video["id"])
    return 0


def _maybe_generate_previews(video_id: int) -> None:
    """After analysis, create keyframe + AI-edited previews when enabled."""
    if not get_settings().frame_edit.enabled_in_analysis:
        return
    print("Generating keyframes and AI-edited previews (Qwen Image Edit)...")
    segments = generate_segment_previews(video_id, progress_cb=_print_progress)
    print()
    edited = sum(1 for s in segments if s.get("edited_frame_path"))
    failed = sum(1 for s in segments if s.get("preview_error"))
    print(f"  previews: {edited}/{len(segments)} edited"
          + (f" ({failed} failed — see segments table)" if failed else ""))


def cmd_previews(args: argparse.Namespace) -> int:
    video = _ensure_video(args.video)
    segments = db.list_segments(video["id"])
    if not segments:
        print("No segments yet — run `analyze` first.", file=sys.stderr)
        return 1
    if not frame_edit_available():
        print("Note: gradio_client is not installed — only raw keyframes will be "
              "extracted (`pip install gradio_client` for AI edits).")
    print(f"Generating previews for {len(segments)} segment(s)...")
    segments = generate_segment_previews(video["id"], force=args.force,
                                         progress_cb=_print_progress)
    print()
    for seg in segments:
        status = (seg["edited_frame_path"] or seg["preview_error"]
                  or seg["keyframe_path"] or "-")
        print(f"  segment {seg['id']:>4} @ {seconds_to_hhmmss(seg['key_moment'] or 0)}: {status}")
    return 0 if any(s.get("edited_frame_path") for s in segments) else 1


def cmd_segments(args: argparse.Namespace) -> int:
    video = _ensure_video(args.video)
    segments = db.list_segments(video["id"])
    if not segments:
        print("No segments yet — run `analyze` first.")
        return 1
    _print_segments(segments)
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    video = _ensure_video(args.video)
    if not whisper_available():
        print("faster-whisper is not installed — `pip install faster-whisper`.",
              file=sys.stderr)
        return 1
    if not video["has_audio"]:
        print("This video has no audio track; nothing to transcribe.", file=sys.stderr)
        return 1
    print(f"Transcribing video {video['id']}... (first run downloads the Whisper model)")
    row = transcribe_and_store(video["id"], force=args.force)
    if row is None:
        print("Transcription produced no result.", file=sys.stderr)
        return 1
    print(f"language : {row['language'] or '?'}   model : {row['model']}   "
          f"segments : {len(row['segments'])}")
    for seg in row["segments"]:
        print(f"  [{seconds_to_hhmmss(seg['start'])} - {seconds_to_hhmmss(seg['end'])}] "
              f"{seg['text']}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    video = _ensure_video(args.video)
    segment = db.get_segment(args.segment_id)
    if segment is None or segment["video_id"] != video["id"]:
        print(f"Segment {args.segment_id} not found for this video. "
              "Run `segments` to list candidates.", file=sys.stderr)
        return 1
    render_id = _create_render_job(video, segment, args)
    print(f"Rendering segment {segment['id']} "
          f"[{seconds_to_hhmmss(segment['start_time'])} +{segment['duration']:.0f}s] ...")
    result = render_segment(render_id, progress_cb=_print_progress)
    print()
    print(f"status : {result['status']}")
    print(f"output : {result['output_path']}")
    print(f"took   : {result['render_seconds']:.1f}s")
    return 0 if result["status"] == "done" else 1


def cmd_run(args: argparse.Namespace) -> int:
    """Full workflow: inspect → analyze → pick top-N → render each."""
    video = _ensure_video(args.video)
    segments = db.list_segments(video["id"])
    if not segments or args.reanalyze:
        print(f"Analyzing video {video['id']}...")
        segments = analyze_video(video["id"], progress_cb=_print_progress)
        print()
        _maybe_generate_previews(video["id"])
    _print_segments(segments)

    if args.top:
        chosen = segments[: args.top]
    else:
        raw = input("Segment ids to render (comma-separated, empty = top 3): ").strip()
        if raw:
            wanted = {int(x) for x in raw.replace(" ", "").split(",") if x}
            chosen = [s for s in segments if s["id"] in wanted]
        else:
            chosen = segments[:3]

    if not chosen:
        print("Nothing selected.", file=sys.stderr)
        return 1

    failures = 0
    for seg in chosen:
        render_id = _create_render_job(video, seg, args)
        print(f"Rendering segment {seg['id']} "
              f"[{seconds_to_hhmmss(seg['start_time'])} +{seg['duration']:.0f}s] ...")
        result = render_segment(render_id, progress_cb=_print_progress)
        print()
        print(f"  -> {result['status']}: {result['output_path'] or result['error']}")
        failures += result["status"] != "done"
    return 1 if failures else 0


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.api.main:app", host=settings.api.host, port=settings.api.port)
    return 0


def _create_render_job(video: dict, segment: dict, args: argparse.Namespace) -> int:
    overlay: OverlaySettings | None = None
    text = getattr(args, "text", None)
    template = getattr(args, "text_template", None)
    if template:
        text = TEXT_TEMPLATES[template]
    if text:
        overlay = OverlaySettings(text=text, position=TextPosition(args.text_position))

    zoom = ZoomSettings() if args.zoom else None
    subtitles = SubtitleSettings() if getattr(args, "subtitles", False) else None
    return db.create_render(
        video_id=video["id"],
        segment_id=segment["id"],
        crop_mode=args.crop_mode,
        overlay=overlay.model_dump() if overlay else None,
        zoom=zoom.model_dump() if zoom else None,
        subtitles=subtitles.model_dump() if subtitles else None,
    )


def _print_segments(segments: list[dict]) -> None:
    print(f"{'id':>4}  {'start':>12}  {'end':>12}  {'dur':>5}  {'score':>6}  reason")
    for seg in segments:
        print(
            f"{seg['id']:>4}  {seconds_to_hhmmss(seg['start_time']):>12}  "
            f"{seconds_to_hhmmss(seg['end_time']):>12}  {seg['duration']:>4.0f}s  "
            f"{seg['total_score']:>6.1f}  {seg['reason']}"
        )


def _print_progress(fraction: float) -> None:
    bar = "#" * int(30 * fraction)
    print(f"\r  [{bar:<30}] {100 * fraction:5.1f}%", end="", flush=True)


def _add_render_options(parser: argparse.ArgumentParser) -> None:
    settings = get_settings()
    parser.add_argument(
        "--crop-mode",
        choices=[m.value for m in CropMode],
        default=settings.crop.default_mode,
        help="How tightly to frame the dancer",
    )
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument(
        "--text-template", choices=sorted(TEXT_TEMPLATES), help="Built-in overlay text"
    )
    text_group.add_argument("--text", help="Custom overlay text")
    parser.add_argument(
        "--text-position",
        choices=[p.value for p in TextPosition],
        default=TextPosition.bottom.value,
    )
    zoom_group = parser.add_mutually_exclusive_group()
    zoom_group.add_argument("--zoom", dest="zoom", action="store_true",
                            help="Add a smooth zoom at the strongest movement moment")
    zoom_group.add_argument("--no-zoom", dest="zoom", action="store_false")
    parser.set_defaults(zoom=settings.zoom.enabled_by_default)
    subs_group = parser.add_mutually_exclusive_group()
    subs_group.add_argument("--subtitles", dest="subtitles", action="store_true",
                            help="Burn word-level animated captions (needs a transcript; "
                                 "run `transcribe` first or let `analyze` create one)")
    subs_group.add_argument("--no-subtitles", dest="subtitles", action="store_false")
    parser.set_defaults(subtitles=settings.subtitles.enabled_by_default)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="dance_shorts_pipeline — long dance video -> vertical Shorts candidates",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Probe metadata + thumbnails, store in DB")
    p_inspect.add_argument("video")
    p_inspect.set_defaults(func=cmd_inspect)

    p_analyze = sub.add_parser("analyze", help="Generate candidate segments")
    p_analyze.add_argument("video")
    p_analyze.set_defaults(func=cmd_analyze)

    p_segments = sub.add_parser("segments", help="List stored candidate segments")
    p_segments.add_argument("video")
    p_segments.set_defaults(func=cmd_segments)

    p_transcribe = sub.add_parser(
        "transcribe", help="Transcribe the audio with Whisper (word timestamps)"
    )
    p_transcribe.add_argument("video")
    p_transcribe.add_argument("--force", action="store_true",
                              help="Re-transcribe even if a transcript exists")
    p_transcribe.set_defaults(func=cmd_transcribe)

    p_previews = sub.add_parser(
        "previews",
        help="Extract a keyframe per segment and create AI-edited previews (Qwen Edit)",
    )
    p_previews.add_argument("video")
    p_previews.add_argument("--force", action="store_true",
                            help="Regenerate previews that already exist")
    p_previews.set_defaults(func=cmd_previews)

    p_render = sub.add_parser("render", help="Render one selected segment to 9:16 MP4")
    p_render.add_argument("video")
    p_render.add_argument("--segment-id", type=int, required=True)
    _add_render_options(p_render)
    p_render.set_defaults(func=cmd_render)

    p_run = sub.add_parser("run", help="Full flow: analyze, select, render")
    p_run.add_argument("video")
    p_run.add_argument("--top", type=int, help="Render the top N segments without prompting")
    p_run.add_argument("--reanalyze", action="store_true", help="Force re-analysis")
    _add_render_options(p_run)
    p_run.set_defaults(func=cmd_run)

    p_api = sub.add_parser("api", help="Start the FastAPI backend")
    p_api.set_defaults(func=cmd_api)

    return parser


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.logging.level, settings.logging.json_logs)
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        log.exception("command failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
