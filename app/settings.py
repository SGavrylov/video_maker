"""Application settings.

All tunables live in a YAML file (``config/default.yaml`` by default) and are
validated through pydantic models.  Any value can be overridden with an
environment variable using ``DSP_`` prefix and ``__`` as the nesting
delimiter, e.g. ``DSP_ANALYSIS__SAMPLE_FPS=2``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    outputs_dir: Path = Path("outputs")
    db_path: Path = Path("data/pipeline.sqlite3")
    thumbnails_dirname: str = "thumbnails"


class InspectionConfig(BaseModel):
    thumbnail_every_seconds: float = 5.0
    thumbnail_width: int = 320


class AnalysisConfig(BaseModel):
    sample_fps: float = 3.0
    pose_sample_stride: int = 1
    flow_width: int = 320
    audio_sample_rate: int = 22050


class SegmentsConfig(BaseModel):
    candidate_durations: list[float] = Field(default=[15.0, 20.0, 30.0, 45.0])
    window_stride_seconds: float = 5.0
    beat_snap_seconds: float = 1.0
    max_overlap: float = 0.30
    max_candidates: int = 10
    min_candidates: int = 5
    min_total_score: float = 20.0


class ScoreWeights(BaseModel):
    motion: float = 0.35
    audio_energy: float = 0.20
    dancer_visibility: float = 0.25
    framing: float = 0.10
    visual_quality: float = 0.10
    speech: float = 0.10


class ScoringConfig(BaseModel):
    weights: ScoreWeights = ScoreWeights()
    norm_low_percentile: float = 10.0
    norm_high_percentile: float = 90.0
    framing_area_low: float = 0.08
    framing_area_high: float = 0.70
    brightness_low: float = 40.0
    brightness_high: float = 210.0
    sharpness_blur_threshold: float = 25.0
    sharpness_good: float = 150.0
    static_motion_threshold: float = 0.15
    speech_full_coverage: float = 0.5


class TranscriptionConfig(BaseModel):
    enabled_in_analysis: bool = True
    model_size: str = "small"
    device: str = "auto"
    compute_type: str = "int8"
    language: str = ""
    beam_size: int = 5


class SubtitlesConfig(BaseModel):
    enabled_by_default: bool = False
    max_words_per_caption: int = 4
    max_caption_seconds: float = 3.0
    max_word_gap_seconds: float = 0.8
    font_name: str = "DejaVu Sans"
    font_size: int = 66
    text_color: str = "#FFFFFF"
    highlight_color: str = "#FFD400"
    outline: int = 3
    margin_fraction: float = 0.18


class FrameEditConfig(BaseModel):
    enabled_in_analysis: bool = True
    space: str = "Gavss/Qwen-Image-Edit-2509-LoRAs-Fast"
    api_name: str = "/infer"
    image_param: str = "input_image"
    prompt_param: str = "prompt"
    prompt: str = "Change the hair to pink."
    extra_params: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: float = 180.0
    insert_flash: bool = True
    flash_duration_seconds: float = 0.1


class CropConfig(BaseModel):
    mode_height_fraction: dict[str, float] = Field(
        default={"full_body": 1.0, "upper_body": 0.72, "close_up": 0.52}
    )
    default_mode: str = "full_body"
    ema_alpha: float = 0.15
    max_center_speed_px: float = 14.0
    hold_last_position_seconds: float = 1.5
    render_pose_stride: int = 2


class ZoomConfig(BaseModel):
    enabled_by_default: bool = False
    duration_seconds: float = 0.8
    max_scale: float = 1.15
    edge_margin_seconds: float = 1.5


class OverlayConfig(BaseModel):
    font_size: int = 64
    opacity: float = 0.9
    fade_in_seconds: float = 0.4
    fade_out_seconds: float = 0.4
    background_box: bool = True
    box_opacity: float = 0.45
    safe_margin_fraction: float = 0.12
    font_file: str = ""


class RenderConfig(BaseModel):
    output_width: int = 1080
    output_height: int = 1920
    video_codec: str = "libx264"
    crf: int = 20
    preset: str = "medium"
    audio_bitrate: str = "128k"
    pixel_format: str = "yuv420p"


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_logs: bool = False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DSP_", env_nested_delimiter="__", extra="ignore"
    )

    paths: PathsConfig = PathsConfig()
    inspection: InspectionConfig = InspectionConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    segments: SegmentsConfig = SegmentsConfig()
    scoring: ScoringConfig = ScoringConfig()
    transcription: TranscriptionConfig = TranscriptionConfig()
    subtitles: SubtitlesConfig = SubtitlesConfig()
    frame_edit: FrameEditConfig = FrameEditConfig()
    crop: CropConfig = CropConfig()
    zoom: ZoomConfig = ZoomConfig()
    overlay: OverlayConfig = OverlayConfig()
    render: RenderConfig = RenderConfig()
    api: ApiConfig = ApiConfig()
    logging: LoggingConfig = LoggingConfig()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    return loaded


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from YAML (DSP_CONFIG or config/default.yaml) + env overrides."""
    config_path = Path(os.environ.get("DSP_CONFIG", str(DEFAULT_CONFIG_PATH)))
    file_values = _load_yaml(config_path)
    return Settings(**file_values)


def reset_settings_cache() -> None:
    """Clear the cached settings (used by tests)."""
    get_settings.cache_clear()
