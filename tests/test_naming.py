"""Unit tests for output filename generation and time formatting."""

from __future__ import annotations

import pytest

from app.utils.naming import output_filename, sanitize_stem
from app.utils.timecode import seconds_to_filename_token, seconds_to_hhmmss


class TestFilenameToken:
    def test_contract_example(self) -> None:
        assert seconds_to_filename_token(42.0) == "00m42s"

    def test_minutes_roll_over(self) -> None:
        assert seconds_to_filename_token(725.0) == "12m05s"

    def test_rounds_fractional_seconds(self) -> None:
        assert seconds_to_filename_token(41.6) == "00m42s"

    def test_negative_rejected(self) -> None:
        with pytest.raises(ValueError):
            seconds_to_filename_token(-1.0)


class TestOutputFilename:
    def test_contract_format(self) -> None:
        assert (
            output_filename("/videos/originalname.mp4", 1, 42.0)
            == "originalname_segment_001_start_00m42s.mp4"
        )

    def test_zero_pads_index(self) -> None:
        name = output_filename("dance.mov", 12, 0.0)
        assert name == "dance_segment_012_start_00m00s.mp4"

    def test_sanitizes_awkward_names(self) -> None:
        name = output_filename("/tmp/my dance (final)!!.mp4", 2, 61.0)
        assert " " not in name and "(" not in name
        assert name.endswith("_segment_002_start_01m01s.mp4")

    def test_index_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            output_filename("a.mp4", 0, 10.0)


class TestSanitizeStem:
    def test_empty_becomes_video(self) -> None:
        assert sanitize_stem("???") == "video"

    def test_keeps_safe_chars(self) -> None:
        assert sanitize_stem("My-Dance_01.final") == "My-Dance_01.final"


class TestHhmmss:
    def test_format(self) -> None:
        assert seconds_to_hhmmss(3725.5) == "01:02:05.500"

    def test_zero(self) -> None:
        assert seconds_to_hhmmss(0.0) == "00:00:00.000"
