"""Word-level animated captions, burned into renders as ASS subtitles.

Pure functions: pick the transcript words that fall inside the rendered
segment, group them into short caption chunks (split on word count, chunk
duration and speech pauses) and emit an ASS document with karaoke ``\\k``
timing so each word lights up as it is spoken.  FFmpeg burns the file via
its ``subtitles`` filter (libass).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.services.transcription import Transcript, Word
from app.settings import SubtitlesConfig
from app.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class CaptionGroup:
    """A few consecutive words shown together as one caption line."""

    words: tuple[Word, ...]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end


def words_in_window(transcript: Transcript, start: float, end: float) -> list[Word]:
    """Words overlapping [start, end), clipped and shifted to clip-relative time."""
    result: list[Word] = []
    for word in transcript.all_words():
        if word.end <= start or word.start >= end:
            continue
        w_start = max(0.0, word.start - start)
        w_end = min(end - start, word.end - start)
        if w_end - w_start <= 1e-3:
            continue
        result.append(Word(text=word.text, start=w_start, end=w_end))
    return result


def group_words(words: list[Word], cfg: SubtitlesConfig) -> list[CaptionGroup]:
    """Split a word stream into caption chunks.

    A new chunk starts when the current one is full, would run too long, or
    a speech pause longer than ``max_word_gap_seconds`` occurs.
    """
    groups: list[CaptionGroup] = []
    current: list[Word] = []
    for word in words:
        if current:
            too_many = len(current) >= max(1, cfg.max_words_per_caption)
            too_long = word.end - current[0].start > cfg.max_caption_seconds
            gap = word.start - current[-1].end > cfg.max_word_gap_seconds
            if too_many or too_long or gap:
                groups.append(CaptionGroup(words=tuple(current)))
                current = []
        current.append(word)
    if current:
        groups.append(CaptionGroup(words=tuple(current)))
    return groups


# ---------------------------------------------------------------------------
# ASS generation
# ---------------------------------------------------------------------------

def _ass_time(seconds: float) -> str:
    """Format seconds as ASS ``H:MM:SS.CC`` (centisecond precision)."""
    seconds = max(0.0, seconds)
    cs_total = int(round(seconds * 100))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_color(hex_color: str) -> str:
    """``#RRGGBB`` -> ASS ``&H00BBGGRR`` (BGR order, zero alpha)."""
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected #RRGGBB color, got {hex_color!r}")
    r, g, b = value[0:2], value[2:4], value[4:6]
    return f"&H00{b}{g}{r}".upper()


def _ass_escape(text: str) -> str:
    """Neutralise characters that ASS treats as markup."""
    return (
        text.replace("\\", "")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
        .strip()
    )


def _dialogue_line(group: CaptionGroup) -> str:
    """One Dialogue event with per-word karaoke timing.

    ``\\k`` durations are centiseconds; each word starts in SecondaryColour
    and flips to PrimaryColour as it is spoken.  Gaps between words are
    absorbed into the preceding word's duration so timing stays aligned.
    """
    parts: list[str] = []
    cursor = group.start
    for i, word in enumerate(group.words):
        # silence before this word (only happens mid-group for short pauses)
        lead = max(0.0, word.start - cursor)
        if lead > 0.01:
            parts.append(f"{{\\k{int(round(lead * 100))}}}")
        duration_cs = max(1, int(round((word.end - word.start) * 100)))
        text = _ass_escape(word.text)
        separator = " " if i < len(group.words) - 1 else ""
        parts.append(f"{{\\k{duration_cs}}}{text}{separator}")
        cursor = word.end
    return (
        f"Dialogue: 0,{_ass_time(group.start)},{_ass_time(group.end)},"
        f"Caption,,0,0,0,,{''.join(parts)}"
    )


def build_ass(
    groups: list[CaptionGroup],
    output_width: int,
    output_height: int,
    cfg: SubtitlesConfig,
) -> str:
    """Build a complete ASS document for one rendered clip."""
    margin_v = int(round(cfg.margin_fraction * output_height))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {output_width}
PlayResY: {output_height}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{cfg.font_name},{cfg.font_size},{_ass_color(cfg.highlight_color)},{_ass_color(cfg.text_color)},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{cfg.outline},1,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    return header + "\n".join(_dialogue_line(g) for g in groups) + "\n"


def build_segment_subtitles(
    transcript: Transcript,
    segment_start: float,
    segment_end: float,
    output_width: int,
    output_height: int,
    cfg: SubtitlesConfig,
) -> str | None:
    """ASS document for the words spoken inside one segment, or None if silent."""
    words = words_in_window(transcript, segment_start, segment_end)
    groups = group_words(words, cfg)
    if not groups:
        return None
    log.info("subtitles built", words=len(words), captions=len(groups))
    return build_ass(groups, output_width, output_height, cfg)
