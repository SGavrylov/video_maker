"""Output filename generation.

Contract: ``originalname_segment_001_start_00m42s.mp4``
"""

from __future__ import annotations

import re
from pathlib import Path

from app.utils.timecode import seconds_to_filename_token

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_stem(stem: str) -> str:
    """Make a filename stem filesystem/URL safe."""
    cleaned = _SAFE_CHARS.sub("_", stem).strip("._")
    return cleaned or "video"


def output_filename(source_path: str | Path, segment_index: int, start_seconds: float) -> str:
    """Build the output filename for a rendered segment.

    ``segment_index`` is 1-based and zero-padded to three digits.
    """
    if segment_index < 1:
        raise ValueError(f"segment_index must be >= 1, got {segment_index}")
    stem = sanitize_stem(Path(source_path).stem)
    token = seconds_to_filename_token(start_seconds)
    return f"{stem}_segment_{segment_index:03d}_start_{token}.mp4"
