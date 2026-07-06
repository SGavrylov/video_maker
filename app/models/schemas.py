"""Pydantic schemas shared by the API, CLI, and services."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class CropMode(str, Enum):
    full_body = "full_body"
    upper_body = "upper_body"
    close_up = "close_up"


class TextPosition(str, Enum):
    top = "top"
    center = "center"
    bottom = "bottom"


#: Manually curated MVP overlay templates (no LLM generation yet).
TEXT_TEMPLATES: dict[str, str] = {
    "wait_for_the_move": "Wait for the move 👀",
    "best_part": "Best part starts here",
    "favorite_move": "Which move was your favorite?",
    "watch_until_end": "Watch until the end",
}


class VideoInfo(BaseModel):
    id: int
    path: str
    filename: str
    duration: float
    fps: float
    width: int
    height: int
    frame_count: int
    has_audio: bool
    thumbnails_dir: str | None = None
    status: str = "inspected"
    error: str | None = None
    created_at: str | None = None
    analyzed_at: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_bool(cls, data: Any) -> Any:
        if isinstance(data, dict) and "has_audio" in data:
            data = {**data, "has_audio": bool(data["has_audio"])}
        return data


class SegmentInfo(BaseModel):
    id: int
    video_id: int
    start_time: float
    end_time: float
    duration: float
    total_score: float
    motion_score: float
    audio_energy_score: float | None = None
    dancer_visibility_score: float
    framing_score: float
    visual_quality_score: float
    speech_score: float | None = None
    key_moment: float | None = None
    keyframe_path: str | None = None
    edited_frame_path: str | None = None
    preview_error: str | None = None
    starts_on_beat: bool = False
    reason: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_bool(cls, data: Any) -> Any:
        if isinstance(data, dict) and "starts_on_beat" in data:
            data = {**data, "starts_on_beat": bool(data["starts_on_beat"])}
        return data


class OverlaySettings(BaseModel):
    """A single text overlay burned into the rendered short."""

    text: str = Field(min_length=1, max_length=120)
    position: TextPosition = TextPosition.bottom
    font_size: int | None = Field(default=None, ge=12, le=200)
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    fade_in: float | None = Field(default=None, ge=0.0, le=5.0)
    fade_out: float | None = Field(default=None, ge=0.0, le=5.0)
    start_time: float | None = Field(default=None, ge=0.0, description="Relative to segment start")
    end_time: float | None = Field(default=None, ge=0.0, description="Relative to segment start")
    background_box: bool | None = None


class ZoomSettings(BaseModel):
    enabled: bool = True
    duration: float = Field(default=0.8, gt=0.0, le=5.0)
    max_scale: float = Field(default=1.15, gt=1.0, le=2.0)


class SubtitleSettings(BaseModel):
    """Word-level animated captions from the video's Whisper transcript."""

    enabled: bool = True
    font_size: int | None = Field(default=None, ge=12, le=200)
    max_words_per_caption: int | None = Field(default=None, ge=1, le=12)


class TranscriptSegmentInfo(BaseModel):
    text: str
    start: float
    end: float
    words: list[dict[str, Any]] = Field(default_factory=list)


class TranscriptInfo(BaseModel):
    video_id: int
    language: str | None = None
    model: str | None = None
    segments: list[TranscriptSegmentInfo]
    created_at: str | None = None


class RenderRequest(BaseModel):
    video_id: int
    segment_id: int
    crop_mode: CropMode = CropMode.full_body
    overlay: OverlaySettings | None = None
    zoom: ZoomSettings | None = None
    subtitles: SubtitleSettings | None = None
    output_width: int | None = Field(default=None, ge=240, le=2160)
    output_height: int | None = Field(default=None, ge=426, le=3840)


class RenderInfo(BaseModel):
    id: int
    video_id: int
    segment_id: int
    crop_mode: str
    overlay: dict[str, Any] | None = None
    zoom: dict[str, Any] | None = None
    subtitles: dict[str, Any] | None = None
    output_width: int | None = None
    output_height: int | None = None
    output_path: str | None = None
    status: str
    progress: float = 0.0
    render_seconds: float | None = None
    error: str | None = None
    created_at: str | None = None
    finished_at: str | None = None
