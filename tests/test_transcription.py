"""Tests for transcript data structures and the speech scoring signal."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import scoring
from app.services.transcription import (
    SpeechSegment,
    Transcript,
    Word,
    speech_coverage_per_second,
    transcript_from_row,
    transcript_to_segments_payload,
)
from app.settings import ScoreWeights


def _transcript(*segments: SpeechSegment) -> Transcript:
    return Transcript(available=True, language="en", model="small", segments=list(segments))


class TestSpeechCoverage:
    def test_empty_transcript_is_all_zero(self) -> None:
        coverage = speech_coverage_per_second(_transcript(), duration=10.0)
        assert coverage.shape == (10,)
        assert not coverage.any()

    def test_full_second_coverage(self) -> None:
        t = _transcript(SpeechSegment(text="hi", start=2.0, end=4.0))
        coverage = speech_coverage_per_second(t, duration=6.0)
        assert coverage[1] == 0.0
        assert coverage[2] == pytest.approx(1.0)
        assert coverage[3] == pytest.approx(1.0)
        assert coverage[4] == 0.0

    def test_partial_second_coverage(self) -> None:
        t = _transcript(SpeechSegment(text="hi", start=1.5, end=1.75))
        coverage = speech_coverage_per_second(t, duration=3.0)
        assert coverage[1] == pytest.approx(0.25)

    def test_segment_beyond_duration_is_clipped(self) -> None:
        t = _transcript(SpeechSegment(text="tail", start=8.0, end=20.0))
        coverage = speech_coverage_per_second(t, duration=10.0)
        assert coverage.shape == (10,)
        assert coverage[8] == pytest.approx(1.0)
        assert coverage[9] == pytest.approx(1.0)

    def test_overlapping_segments_clip_at_one(self) -> None:
        t = _transcript(
            SpeechSegment(text="a", start=0.0, end=1.0),
            SpeechSegment(text="b", start=0.0, end=1.0),
        )
        coverage = speech_coverage_per_second(t, duration=1.0)
        assert coverage[0] == pytest.approx(1.0)


class TestSpeechScore:
    def test_none_without_transcript(self) -> None:
        assert scoring.speech_score(None, full_coverage=0.5) is None

    def test_full_coverage_scores_100(self) -> None:
        window = np.array([0.5, 0.6, 0.7])
        assert scoring.speech_score(window, full_coverage=0.5) == 100.0

    def test_zero_coverage_scores_0(self) -> None:
        assert scoring.speech_score(np.zeros(5), full_coverage=0.5) == 0.0

    def test_speech_weight_included_in_total(self) -> None:
        with_speech = scoring.ComponentScores(
            motion=50.0, audio_energy=50.0, dancer_visibility=50.0,
            framing=50.0, visual_quality=50.0, speech=100.0,
        )
        without = scoring.ComponentScores(
            motion=50.0, audio_energy=50.0, dancer_visibility=50.0,
            framing=50.0, visual_quality=50.0, speech=None,
        )
        weights = ScoreWeights()
        assert scoring.total_score(with_speech, weights) > scoring.total_score(without, weights)
        # without speech, weights renormalise -> identical components = 50
        assert scoring.total_score(without, weights) == pytest.approx(50.0)

    def test_reason_mentions_speech(self) -> None:
        components = scoring.ComponentScores(
            motion=85.0, audio_energy=75.0, dancer_visibility=92.0,
            framing=80.0, visual_quality=90.0, speech=85.0,
        )
        reason = scoring.build_reason(components, visibility_pct=92.0, starts_on_beat=False)
        assert "vocals/speech" in reason

    def test_reason_silent_when_no_transcript(self) -> None:
        components = scoring.ComponentScores(
            motion=85.0, audio_energy=75.0, dancer_visibility=92.0,
            framing=80.0, visual_quality=90.0,
        )
        reason = scoring.build_reason(components, visibility_pct=92.0, starts_on_beat=False)
        assert "vocals" not in reason


class TestSerialisation:
    def test_round_trip(self) -> None:
        original = _transcript(
            SpeechSegment(
                text="hello world",
                start=1.0,
                end=2.5,
                words=(Word("hello", 1.0, 1.6), Word("world", 1.8, 2.5)),
            )
        )
        payload = transcript_to_segments_payload(original)
        rebuilt = transcript_from_row(
            {"language": "en", "model": "small", "segments": payload}
        )
        assert rebuilt.available
        assert rebuilt.language == "en"
        assert len(rebuilt.segments) == 1
        seg = rebuilt.segments[0]
        assert seg.text == "hello world"
        assert seg.words == (Word("hello", 1.0, 1.6), Word("world", 1.8, 2.5))

    def test_none_row_means_unavailable(self) -> None:
        transcript = transcript_from_row(None)
        assert not transcript.available
        assert transcript.all_words() == []
