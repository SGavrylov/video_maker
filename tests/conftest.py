"""Shared test fixtures."""

from __future__ import annotations

import pytest

from app.settings import CropConfig, ScoringConfig, ZoomConfig


@pytest.fixture()
def scoring_cfg() -> ScoringConfig:
    return ScoringConfig()


@pytest.fixture()
def crop_cfg() -> CropConfig:
    return CropConfig()


@pytest.fixture()
def zoom_cfg() -> ZoomConfig:
    return ZoomConfig()
