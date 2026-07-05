"""Time formatting helpers."""

from __future__ import annotations


def seconds_to_filename_token(seconds: float) -> str:
    """Format a start time for filenames: ``42.0 -> '00m42s'``, ``725 -> '12m05s'``.

    Minutes are total minutes (no hour component), matching the output
    filename contract ``originalname_segment_001_start_00m42s.mp4``.
    """
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}m{secs:02d}s"


def seconds_to_hhmmss(seconds: float) -> str:
    """``3725.5 -> '01:02:05.500'`` — used for ffmpeg ``-ss``/``-t`` and display."""
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    millis = int(round(seconds * 1000))
    secs, ms = divmod(millis, 1000)
    minutes, s = divmod(secs, 60)
    hours, m = divmod(minutes, 60)
    return f"{hours:02d}:{m:02d}:{s:02d}.{ms:03d}"
