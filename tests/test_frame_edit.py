"""Tests for key-moment selection and AI-preview result parsing."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import scoring
from app.services.frame_edit import first_image_path, flash_window


class TestPeakMotionOffset:
    def test_picks_center_of_strongest_second(self) -> None:
        motion = np.array([0.1, 0.2, 5.0, 0.3])
        assert scoring.peak_motion_offset(motion) == pytest.approx(2.5)

    def test_flat_motion_falls_back_to_window_center(self) -> None:
        motion = np.full(10, 1.0)
        assert scoring.peak_motion_offset(motion) == pytest.approx(5.0)

    def test_empty_window(self) -> None:
        assert scoring.peak_motion_offset(np.zeros(0)) == 0.0

    def test_all_nan_falls_back_to_center(self) -> None:
        motion = np.full(4, np.nan)
        assert scoring.peak_motion_offset(motion) == pytest.approx(2.0)

    def test_offset_stays_inside_window(self) -> None:
        motion = np.array([0.0, 0.0, 0.0, 9.0])
        offset = scoring.peak_motion_offset(motion)
        assert 0.0 <= offset <= motion.size


class TestFlashWindow:
    def test_centred_on_key_moment(self) -> None:
        # segment 10..30, key moment at 15 -> clip-relative 5.0, flash 0.1 s
        window = flash_window(15.0, 10.0, 20.0, 0.1)
        assert window == pytest.approx((4.95, 5.05))

    def test_clamped_at_clip_start(self) -> None:
        window = flash_window(10.0, 10.0, 20.0, 0.1)
        assert window == pytest.approx((0.0, 0.1))

    def test_clamped_at_clip_end(self) -> None:
        window = flash_window(30.0, 10.0, 20.0, 0.1)
        assert window is not None
        assert window[1] == pytest.approx(20.0)
        assert window[1] - window[0] == pytest.approx(0.1)

    def test_missing_key_moment_uses_clip_middle(self) -> None:
        window = flash_window(None, 10.0, 20.0, 0.1)
        assert window == pytest.approx((9.95, 10.05))

    def test_disabled_or_too_short_clip(self) -> None:
        assert flash_window(15.0, 10.0, 20.0, 0.0) is None
        assert flash_window(15.0, 10.0, 0.05, 0.1) is None


class TestFirstImagePath:
    def test_plain_path(self, tmp_path) -> None:
        img = tmp_path / "out.png"
        img.write_bytes(b"x")
        assert first_image_path(str(img)) == str(img)

    def test_nonexistent_path_rejected(self) -> None:
        assert first_image_path("/nope/never/out.png") is None

    def test_non_image_string_rejected(self, tmp_path) -> None:
        txt = tmp_path / "seed.txt"
        txt.write_text("42")
        assert first_image_path(str(txt)) is None

    def test_filedata_dict(self, tmp_path) -> None:
        img = tmp_path / "edit.webp"
        img.write_bytes(b"x")
        result = {"path": str(img), "url": "http://x/file", "meta": {"_type": "gradio.FileData"}}
        assert first_image_path(result) == str(img)

    def test_gallery_with_seed_tuple(self, tmp_path) -> None:
        img = tmp_path / "g.jpg"
        img.write_bytes(b"x")
        result = ([{"image": {"path": str(img)}}, None], 1234)
        assert first_image_path(result) == str(img)

    def test_no_image_anywhere(self) -> None:
        assert first_image_path((42, "hello", {"seed": 7}, [None])) is None
