"""Stage 4 — text overlays, rendered with FFmpeg ``drawtext``.

Builds a drawtext filter with position, opacity, fade-in/out, timing window
and an optional background box.  Text is passed via a temp *textfile* so no
drawtext escaping of user text is needed (emoji included, glyph support
depends on the configured font).
"""

from __future__ import annotations

from pathlib import Path

from app.models.schemas import OverlaySettings, TextPosition
from app.settings import OverlayConfig
from app.utils.logging import get_logger

log = get_logger(__name__)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


def resolve_font_file(cfg: OverlayConfig) -> str | None:
    """Pick the configured font file, or auto-detect a common system font."""
    if cfg.font_file:
        if Path(cfg.font_file).is_file():
            return cfg.font_file
        log.warning("configured font_file not found, auto-detecting", font=cfg.font_file)
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    log.warning("no known font file found; drawtext will use fontconfig default")
    return None


def _escape_path(path: str) -> str:
    """Escape a path for use as a drawtext option value."""
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_drawtext_filter(
    overlay: OverlaySettings,
    segment_duration: float,
    output_height: int,
    cfg: OverlayConfig,
    textfile: str | Path,
) -> str:
    """Build the drawtext filter string for one overlay.

    Times inside the filter are relative to the rendered clip (t=0 at
    segment start).
    """
    font_size = overlay.font_size or cfg.font_size
    opacity = overlay.opacity if overlay.opacity is not None else cfg.opacity
    fade_in = overlay.fade_in if overlay.fade_in is not None else cfg.fade_in_seconds
    fade_out = overlay.fade_out if overlay.fade_out is not None else cfg.fade_out_seconds
    start = overlay.start_time if overlay.start_time is not None else 0.0
    end = overlay.end_time if overlay.end_time is not None else min(4.0, segment_duration)
    start = max(0.0, min(start, segment_duration))
    end = max(start + 0.1, min(end, segment_duration))
    use_box = overlay.background_box if overlay.background_box is not None else cfg.background_box

    margin = int(round(cfg.safe_margin_fraction * output_height))
    if overlay.position is TextPosition.top:
        y_expr = str(margin)
    elif overlay.position is TextPosition.center:
        y_expr = "(h-text_h)/2"
    else:
        y_expr = f"h-text_h-{margin}"

    alpha = (
        f"if(lt(t,{start:.3f}),0,"
        f"if(lt(t,{start + fade_in:.3f}),(t-{start:.3f})/{max(fade_in, 1e-3):.3f},"
        f"if(gt(t,{end:.3f}),0,"
        f"if(gt(t,{end - fade_out:.3f}),({end:.3f}-t)/{max(fade_out, 1e-3):.3f},1))))"
        f"*{opacity:.3f}"
    )

    parts = [
        f"textfile='{_escape_path(str(textfile))}'",
        f"fontsize={font_size}",
        "fontcolor=white",
        f"x=(w-text_w)/2",
        f"y={y_expr}",
        f"alpha='{alpha}'",
        f"enable='between(t,{start:.3f},{end:.3f})'",
        "borderw=2",
        "bordercolor=black@0.6",
    ]
    font_file = resolve_font_file(cfg)
    if font_file:
        parts.insert(1, f"fontfile='{_escape_path(font_file)}'")
    if use_box:
        parts += [
            "box=1",
            f"boxcolor=black@{cfg.box_opacity:.2f}",
            "boxborderw=18",
        ]
    return "drawtext=" + ":".join(parts)
