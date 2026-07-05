"""Unit tests for drawtext overlay filter construction."""

from __future__ import annotations

from app.models.schemas import OverlaySettings, TextPosition
from app.services.overlay import build_drawtext_filter
from app.settings import OverlayConfig


def _build(overlay: OverlaySettings, duration: float = 15.0) -> str:
    return build_drawtext_filter(
        overlay, duration, output_height=1920, cfg=OverlayConfig(), textfile="/tmp/o.txt"
    )


class TestDrawtext:
    def test_positions(self) -> None:
        top = _build(OverlaySettings(text="hi", position=TextPosition.top))
        center = _build(OverlaySettings(text="hi", position=TextPosition.center))
        bottom = _build(OverlaySettings(text="hi", position=TextPosition.bottom))
        margin = int(0.12 * 1920)
        assert f"y={margin}" in top
        assert "y=(h-text_h)/2" in center
        assert f"y=h-text_h-{margin}" in bottom

    def test_uses_textfile_not_inline_text(self) -> None:
        result = _build(OverlaySettings(text="don't:break=me"))
        assert "textfile=" in result
        assert "don't" not in result

    def test_fade_and_timing_window(self) -> None:
        result = _build(
            OverlaySettings(text="hi", start_time=1.0, end_time=5.0, fade_in=0.5, fade_out=0.5)
        )
        assert "enable='between(t,1.000,5.000)'" in result
        assert "alpha=" in result
        assert "(t-1.000)/0.500" in result

    def test_end_clamped_to_segment(self) -> None:
        result = _build(OverlaySettings(text="hi", start_time=0.0, end_time=99.0), duration=10.0)
        assert "between(t,0.000,10.000)" in result

    def test_background_box_toggle(self) -> None:
        boxed = _build(OverlaySettings(text="hi", background_box=True))
        plain = _build(OverlaySettings(text="hi", background_box=False))
        assert "box=1" in boxed
        assert "box=1" not in plain

    def test_custom_font_size_and_opacity(self) -> None:
        result = _build(OverlaySettings(text="hi", font_size=90, opacity=0.5))
        assert "fontsize=90" in result
        assert "*0.500" in result
