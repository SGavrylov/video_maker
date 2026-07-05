"""Unit tests for the transparent scoring formula and candidate selection."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import scoring
from app.settings import ScoreWeights, ScoringConfig


class TestNormalization:
    def test_maps_range_to_0_100(self) -> None:
        assert scoring.normalize_to_100(0.0, 0.0, 10.0) == 0.0
        assert scoring.normalize_to_100(5.0, 0.0, 10.0) == 50.0
        assert scoring.normalize_to_100(10.0, 0.0, 10.0) == 100.0

    def test_clips_out_of_range(self) -> None:
        assert scoring.normalize_to_100(-5.0, 0.0, 10.0) == 0.0
        assert scoring.normalize_to_100(25.0, 0.0, 10.0) == 100.0

    def test_degenerate_reference_is_neutral(self) -> None:
        assert scoring.normalize_to_100(3.0, 5.0, 5.0) == 50.0

    def test_robust_reference_uses_percentiles(self) -> None:
        values = np.linspace(0, 100, 101)
        lo, hi = scoring.robust_reference(values, 10.0, 90.0)
        assert lo == pytest.approx(10.0)
        assert hi == pytest.approx(90.0)

    def test_robust_reference_empty(self) -> None:
        lo, hi = scoring.robust_reference(np.array([]), 10.0, 90.0)
        assert hi > lo


class TestComponentScores:
    def test_visibility_is_percentage(self) -> None:
        visible = np.array([1.0, 1.0, 0.0, 1.0])
        assert scoring.dancer_visibility_score(visible) == pytest.approx(75.0)

    def test_visibility_empty_window(self) -> None:
        assert scoring.dancer_visibility_score(np.array([])) == 0.0

    def test_framing_perfect_inside_range(self) -> None:
        assert scoring.framing_frame_score(0.3, 0.08, 0.70) == 100.0

    def test_framing_penalises_tiny_and_huge(self) -> None:
        assert scoring.framing_frame_score(0.04, 0.08, 0.70) == pytest.approx(50.0)
        assert scoring.framing_frame_score(0.85, 0.08, 0.70) == pytest.approx(50.0)
        assert scoring.framing_frame_score(0.0, 0.08, 0.70) == 0.0

    def test_visual_quality_penalises_dark(self, scoring_cfg: ScoringConfig) -> None:
        dark = scoring.visual_quality_score(
            np.array([10.0]), np.array([200.0]), scoring_cfg
        )
        bright = scoring.visual_quality_score(
            np.array([120.0]), np.array([200.0]), scoring_cfg
        )
        assert dark < bright

    def test_visual_quality_penalises_blur(self, scoring_cfg: ScoringConfig) -> None:
        blurry = scoring.visual_quality_score(
            np.array([120.0]), np.array([5.0]), scoring_cfg
        )
        sharp = scoring.visual_quality_score(
            np.array([120.0]), np.array([300.0]), scoring_cfg
        )
        assert blurry < sharp

    def test_audio_none_when_unavailable(self) -> None:
        assert scoring.audio_energy_score(None, (0.0, 1.0)) is None


class TestTotalScore:
    def test_exact_weighted_sum(self) -> None:
        components = scoring.ComponentScores(
            motion=80.0, audio_energy=60.0, dancer_visibility=90.0,
            framing=70.0, visual_quality=50.0,
        )
        weights = ScoreWeights()
        expected = 80 * 0.35 + 60 * 0.20 + 90 * 0.25 + 70 * 0.10 + 50 * 0.10
        assert scoring.total_score(components, weights) == pytest.approx(expected)

    def test_weights_renormalised_without_audio(self) -> None:
        components = scoring.ComponentScores(
            motion=100.0, audio_energy=None, dancer_visibility=100.0,
            framing=100.0, visual_quality=100.0,
        )
        # all remaining components are perfect -> score must still be 100
        assert scoring.total_score(components, ScoreWeights()) == pytest.approx(100.0)

    def test_bounded_0_100(self) -> None:
        components = scoring.ComponentScores(
            motion=0.0, audio_energy=0.0, dancer_visibility=0.0,
            framing=0.0, visual_quality=0.0,
        )
        assert scoring.total_score(components, ScoreWeights()) == 0.0


class TestTemporalIoU:
    def test_identical_intervals(self) -> None:
        assert scoring.temporal_iou(0, 10, 0, 10) == 1.0

    def test_disjoint_intervals(self) -> None:
        assert scoring.temporal_iou(0, 10, 20, 30) == 0.0

    def test_half_overlap(self) -> None:
        assert scoring.temporal_iou(0, 10, 5, 15) == pytest.approx(5.0 / 15.0)


class TestCandidateSelection:
    @staticmethod
    def _cand(start: float, end: float, score: float) -> dict:
        return {"start_time": start, "end_time": end, "total_score": score}

    def test_keeps_best_and_drops_heavy_overlap(self) -> None:
        candidates = [
            self._cand(0, 20, 90.0),
            self._cand(2, 22, 85.0),   # IoU with first = 18/24 -> dropped
            self._cand(40, 60, 70.0),
        ]
        selected = scoring.select_candidates(candidates, max_overlap=0.30, max_count=10)
        scores = [c["total_score"] for c in selected]
        assert scores == [90.0, 70.0]

    def test_respects_max_count(self) -> None:
        candidates = [self._cand(i * 100, i * 100 + 20, 50.0 + i) for i in range(8)]
        selected = scoring.select_candidates(candidates, max_overlap=0.30, max_count=3)
        assert len(selected) == 3
        assert selected[0]["total_score"] == max(c["total_score"] for c in candidates)

    def test_sorted_by_score_desc(self) -> None:
        candidates = [self._cand(0, 20, 40.0), self._cand(100, 120, 90.0)]
        selected = scoring.select_candidates(candidates, max_overlap=0.30, max_count=10)
        assert [c["total_score"] for c in selected] == [90.0, 40.0]


class TestReasonText:
    def test_mentions_beat_and_visibility(self) -> None:
        components = scoring.ComponentScores(
            motion=85.0, audio_energy=75.0, dancer_visibility=92.0,
            framing=80.0, visual_quality=90.0,
        )
        reason = scoring.build_reason(components, visibility_pct=92.0, starts_on_beat=True)
        assert "High movement intensity" in reason
        assert "strong audio energy" in reason
        assert "92%" in reason
        assert "begins near a beat" in reason
        assert reason.endswith(".")

    def test_handles_missing_audio(self) -> None:
        components = scoring.ComponentScores(
            motion=30.0, audio_energy=None, dancer_visibility=10.0,
            framing=10.0, visual_quality=20.0,
        )
        reason = scoring.build_reason(components, visibility_pct=10.0, starts_on_beat=False)
        assert "no audio track" in reason
        assert "begins near a beat" not in reason
