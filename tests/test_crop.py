"""Unit tests for crop geometry, smoothing, fallbacks and zoom easing."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import crop
from app.settings import CropConfig, ZoomConfig


class TestCropSize:
    def test_full_body_uses_full_height(self, crop_cfg: CropConfig) -> None:
        w, h = crop.crop_size_for_mode(1920, 1080, "full_body", crop_cfg)
        assert h == 1080
        assert w == pytest.approx(1080 * 9 / 16, abs=2)
        assert w % 2 == 0 and h % 2 == 0

    def test_tighter_modes_are_smaller(self, crop_cfg: CropConfig) -> None:
        full = crop.crop_size_for_mode(1920, 1080, "full_body", crop_cfg)
        upper = crop.crop_size_for_mode(1920, 1080, "upper_body", crop_cfg)
        close = crop.crop_size_for_mode(1920, 1080, "close_up", crop_cfg)
        assert close[1] < upper[1] < full[1]

    def test_keeps_9_16_aspect(self, crop_cfg: CropConfig) -> None:
        for mode in ("full_body", "upper_body", "close_up"):
            w, h = crop.crop_size_for_mode(3840, 2160, mode, crop_cfg)
            assert w / h == pytest.approx(9 / 16, abs=0.01)

    def test_narrow_source_fits_width(self, crop_cfg: CropConfig) -> None:
        # source narrower than 9:16 of its height (e.g. already vertical-ish)
        w, h = crop.crop_size_for_mode(500, 1080, "full_body", crop_cfg)
        assert w <= 500
        assert h <= 1080

    def test_unknown_mode_raises(self, crop_cfg: CropConfig) -> None:
        with pytest.raises(ValueError, match="Unknown crop mode"):
            crop.crop_size_for_mode(1920, 1080, "extreme_close_up", crop_cfg)


class TestClamping:
    def test_center_within_bounds(self) -> None:
        win = crop.clamp_window(960, 540, 608, 1080, 1920, 1080)
        assert win.x == 960 - 304
        assert win.y == 0

    def test_never_exceeds_left_top(self) -> None:
        win = crop.clamp_window(-500, -500, 608, 1080, 1920, 1080)
        assert win.x == 0 and win.y == 0

    def test_never_exceeds_right_bottom(self) -> None:
        win = crop.clamp_window(5000, 5000, 608, 1080, 1920, 1080)
        assert win.x + win.width <= 1920
        assert win.y + win.height <= 1080


class TestMissingCenters:
    def test_short_gap_holds_last_position(self) -> None:
        raw = [(100.0, 100.0), None, None, (200.0, 200.0)]
        filled = crop.fill_missing_centers(raw, hold_frames=5, default=(960.0, 540.0))
        assert filled[1] == (100.0, 100.0)
        assert filled[2] == (100.0, 100.0)
        assert filled[3] == (200.0, 200.0)

    def test_long_gap_drifts_to_default(self) -> None:
        raw: list[tuple[float, float] | None] = [(100.0, 100.0)] + [None] * 10
        filled = crop.fill_missing_centers(raw, hold_frames=2, default=(960.0, 540.0))
        # after the hold window the crop eases toward frame centre
        assert filled[2] == (100.0, 100.0)
        assert filled[-1] == (960.0, 540.0)
        assert filled[4][0] > 100.0

    def test_all_missing_uses_default(self) -> None:
        filled = crop.fill_missing_centers([None, None], hold_frames=3, default=(960.0, 540.0))
        assert filled == [(960.0, 540.0), (960.0, 540.0)]

    def test_leading_gap_uses_first_detection(self) -> None:
        raw = [None, None, (300.0, 300.0)]
        filled = crop.fill_missing_centers(raw, hold_frames=3, default=(960.0, 540.0))
        assert filled[0] == (300.0, 300.0)


class TestSmoothing:
    def test_ema_reduces_jitter(self) -> None:
        rng = np.random.default_rng(42)
        noisy = [(500.0 + float(rng.normal(0, 30)), 500.0) for _ in range(200)]
        smoothed = crop.smooth_centers(noisy, alpha=0.15, max_step_px=14.0)
        raw_jitter = np.std(np.diff([c[0] for c in noisy]))
        smooth_jitter = np.std(np.diff([c[0] for c in smoothed]))
        assert smooth_jitter < raw_jitter / 2

    def test_speed_limit_enforced(self) -> None:
        centers = [(0.0, 0.0), (1000.0, 0.0)]
        smoothed = crop.smooth_centers(centers, alpha=1.0, max_step_px=14.0)
        step = smoothed[1][0] - smoothed[0][0]
        assert step <= 14.0 + 1e-9

    def test_empty_input(self) -> None:
        assert crop.smooth_centers([], alpha=0.2, max_step_px=10.0) == []


class TestInterpolation:
    def test_linear_between_samples(self) -> None:
        sampled = [(0, (0.0, 0.0)), (4, (40.0, 0.0))]
        result = crop.interpolate_centers(sampled, n_frames=5)
        assert result[2] == pytest.approx((20.0, 0.0))

    def test_gap_beyond_max_stays_none(self) -> None:
        sampled = [(0, (0.0, 0.0)), (100, (40.0, 0.0))]
        result = crop.interpolate_centers(sampled, n_frames=101, max_gap=10)
        assert result[50] is None
        assert result[0] == (0.0, 0.0)
        assert result[100] == (40.0, 0.0)


class TestCropTrack:
    def test_track_always_inside_bounds(self, crop_cfg: CropConfig) -> None:
        rng = np.random.default_rng(7)
        raw: list[tuple[float, float] | None] = [
            (float(rng.uniform(-200, 2200)), float(rng.uniform(-200, 1300)))
            for _ in range(120)
        ]
        raw[10:20] = [None] * 10  # simulate detection loss
        track = crop.build_crop_track(raw, 1920, 1080, "full_body", 30.0, crop_cfg)
        assert len(track) == 120
        for win in track:
            assert 0 <= win.x and win.x + win.width <= 1920
            assert 0 <= win.y and win.y + win.height <= 1080

    def test_no_detections_centres_crop(self, crop_cfg: CropConfig) -> None:
        track = crop.build_crop_track([None] * 30, 1920, 1080, "full_body", 30.0, crop_cfg)
        win = track[0]
        assert win.x + win.width / 2 == pytest.approx(960, abs=2)


class TestZoom:
    def test_identity_outside_event(self, zoom_cfg: ZoomConfig) -> None:
        assert crop.zoom_scale_at(0.0, 5.0, zoom_cfg) == 1.0
        assert crop.zoom_scale_at(5.0 + zoom_cfg.duration_seconds + 0.1, 5.0, zoom_cfg) == 1.0

    def test_peak_at_event_middle(self, zoom_cfg: ZoomConfig) -> None:
        mid = 5.0 + zoom_cfg.duration_seconds / 2
        assert crop.zoom_scale_at(mid, 5.0, zoom_cfg) == pytest.approx(zoom_cfg.max_scale)

    def test_easing_is_smooth_and_bounded(self, zoom_cfg: ZoomConfig) -> None:
        ts = np.linspace(5.0, 5.0 + zoom_cfg.duration_seconds, 100)
        scales = [crop.zoom_scale_at(float(t), 5.0, zoom_cfg) for t in ts]
        assert all(1.0 <= s <= zoom_cfg.max_scale + 1e-9 for s in scales)
        # ramps up then down
        assert scales[50] > scales[5]
        assert scales[50] > scales[-5]

    def test_apply_zoom_shrinks_window_and_stays_in_bounds(self) -> None:
        win = crop.CropWindow(x=0, y=0, width=608, height=1080)
        zoomed = crop.apply_zoom(win, 1.15, 1920, 1080)
        assert zoomed.width < win.width
        assert zoomed.height < win.height
        assert zoomed.x >= 0 and zoomed.y >= 0
        assert zoomed.x + zoomed.width <= 1920
        assert zoomed.y + zoomed.height <= 1080

    def test_pick_zoom_moment_prefers_peak_motion(self, zoom_cfg: ZoomConfig) -> None:
        motion = np.zeros(30)
        motion[12] = 10.0
        start_rel = crop.pick_zoom_moment(motion, 0.0, 30.0, zoom_cfg)
        peak = start_rel + zoom_cfg.duration_seconds / 2
        assert peak == pytest.approx(12.5, abs=1.0)

    def test_pick_zoom_moment_respects_margins(self, zoom_cfg: ZoomConfig) -> None:
        motion = np.zeros(20)
        motion[0] = 100.0  # peak at the very edge
        start_rel = crop.pick_zoom_moment(motion, 0.0, 20.0, zoom_cfg)
        assert start_rel >= zoom_cfg.edge_margin_seconds
