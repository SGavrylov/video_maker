"""Tests for caption grouping and ASS subtitle generation."""

from __future__ import annotations

import pytest

from app.services.subtitles import (
    CaptionGroup,
    _ass_color,
    _ass_escape,
    _ass_time,
    build_ass,
    build_segment_subtitles,
    group_words,
    words_in_window,
)
from app.services.transcription import SpeechSegment, Transcript, Word
from app.settings import SubtitlesConfig


@pytest.fixture()
def subs_cfg() -> SubtitlesConfig:
    return SubtitlesConfig()


def _words(*triples: tuple[str, float, float]) -> list[Word]:
    return [Word(text=t, start=s, end=e) for t, s, e in triples]


class TestWordsInWindow:
    def _transcript(self) -> Transcript:
        return Transcript(
            available=True,
            segments=[
                SpeechSegment(
                    text="one two three",
                    start=10.0,
                    end=13.0,
                    words=(
                        Word("one", 10.0, 10.5),
                        Word("two", 11.0, 11.5),
                        Word("three", 12.0, 12.8),
                    ),
                )
            ],
        )

    def test_shifts_to_clip_relative_time(self) -> None:
        words = words_in_window(self._transcript(), 10.0, 15.0)
        assert [w.text for w in words] == ["one", "two", "three"]
        assert words[0].start == pytest.approx(0.0)
        assert words[1].start == pytest.approx(1.0)

    def test_excludes_words_outside_window(self) -> None:
        words = words_in_window(self._transcript(), 11.0, 12.0)
        assert [w.text for w in words] == ["two"]

    def test_clips_word_crossing_the_boundary(self) -> None:
        words = words_in_window(self._transcript(), 10.0, 12.5)
        assert words[-1].text == "three"
        assert words[-1].end == pytest.approx(2.5)


class TestGroupWords:
    def test_splits_on_max_words(self, subs_cfg: SubtitlesConfig) -> None:
        subs_cfg.max_words_per_caption = 2
        words = _words(("a", 0, 0.2), ("b", 0.3, 0.5), ("c", 0.6, 0.8))
        groups = group_words(words, subs_cfg)
        assert [len(g.words) for g in groups] == [2, 1]

    def test_splits_on_pause(self, subs_cfg: SubtitlesConfig) -> None:
        words = _words(("a", 0, 0.2), ("b", 5.0, 5.2))  # 4.8 s pause
        groups = group_words(words, subs_cfg)
        assert len(groups) == 2

    def test_splits_on_caption_duration(self, subs_cfg: SubtitlesConfig) -> None:
        subs_cfg.max_caption_seconds = 1.0
        subs_cfg.max_word_gap_seconds = 10.0
        words = _words(("a", 0, 0.4), ("b", 0.5, 0.9), ("c", 1.0, 1.4))
        groups = group_words(words, subs_cfg)
        assert len(groups) == 2

    def test_empty_input(self, subs_cfg: SubtitlesConfig) -> None:
        assert group_words([], subs_cfg) == []

    def test_group_time_bounds(self, subs_cfg: SubtitlesConfig) -> None:
        words = _words(("a", 1.0, 1.4), ("b", 1.5, 2.0))
        (group,) = group_words(words, subs_cfg)
        assert group.start == 1.0
        assert group.end == 2.0


class TestAssFormatting:
    def test_time_format(self) -> None:
        assert _ass_time(0.0) == "0:00:00.00"
        assert _ass_time(61.5) == "0:01:01.50"
        assert _ass_time(3600.0) == "1:00:00.00"
        assert _ass_time(-1.0) == "0:00:00.00"

    def test_color_conversion_is_bgr(self) -> None:
        assert _ass_color("#FFD400") == "&H0000D4FF"
        assert _ass_color("#FFFFFF") == "&H00FFFFFF"

    def test_color_rejects_garbage(self) -> None:
        with pytest.raises(ValueError):
            _ass_color("red")

    def test_escape_strips_markup(self) -> None:
        assert _ass_escape("{\\b1}hey}") == "(b1)hey)"
        assert _ass_escape("two\nlines") == "two lines"


class TestBuildAss:
    def test_document_structure(self, subs_cfg: SubtitlesConfig) -> None:
        groups = [CaptionGroup(words=tuple(_words(("hey", 0.0, 0.5), ("you", 0.6, 1.0))))]
        doc = build_ass(groups, 1080, 1920, subs_cfg)
        assert "PlayResX: 1080" in doc
        assert "PlayResY: 1920" in doc
        assert "Style: Caption," in doc
        assert doc.count("Dialogue:") == 1

    def test_karaoke_timing_in_centiseconds(self, subs_cfg: SubtitlesConfig) -> None:
        groups = [CaptionGroup(words=tuple(_words(("hey", 0.0, 0.5), ("you", 0.6, 1.0))))]
        doc = build_ass(groups, 1080, 1920, subs_cfg)
        line = next(l for l in doc.splitlines() if l.startswith("Dialogue:"))
        assert "{\\k50}hey" in line          # 0.5 s word -> 50 cs
        assert "{\\k10}" in line             # 0.1 s gap absorbed as lead
        assert "{\\k40}you" in line          # 0.4 s word -> 40 cs
        assert line.startswith("Dialogue: 0,0:00:00.00,0:00:01.00,Caption")

    def test_margin_follows_fraction(self, subs_cfg: SubtitlesConfig) -> None:
        subs_cfg.margin_fraction = 0.25
        groups = [CaptionGroup(words=tuple(_words(("x", 0.0, 0.5))))]
        doc = build_ass(groups, 1080, 1920, subs_cfg)
        assert ",480,1" in doc  # MarginV = 0.25 * 1920


class TestBuildSegmentSubtitles:
    def test_returns_none_for_silent_segment(self, subs_cfg: SubtitlesConfig) -> None:
        transcript = Transcript(
            available=True,
            segments=[
                SpeechSegment(
                    text="早い", start=100.0, end=101.0, words=(Word("早い", 100.0, 101.0),)
                )
            ],
        )
        assert build_segment_subtitles(transcript, 0.0, 30.0, 1080, 1920, subs_cfg) is None

    def test_builds_for_overlapping_speech(self, subs_cfg: SubtitlesConfig) -> None:
        transcript = Transcript(
            available=True,
            segments=[
                SpeechSegment(
                    text="drop it", start=12.0, end=13.0,
                    words=(Word("drop", 12.0, 12.4), Word("it", 12.5, 13.0)),
                )
            ],
        )
        doc = build_segment_subtitles(transcript, 10.0, 30.0, 1080, 1920, subs_cfg)
        assert doc is not None
        assert "drop" in doc
        # clip-relative: word starts 2 s into the segment
        assert "0:00:02.00" in doc
