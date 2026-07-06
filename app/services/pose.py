"""MediaPipe Pose wrapper.

Estimates the dancer's centre and bounding box from pose landmarks
(shoulders, hips, face and the full landmark bounding box).

Supports both MediaPipe APIs:

* **Tasks API** (mediapipe >= 0.10.x, ``PoseLandmarker``) — preferred; the
  lite model file is auto-downloaded to ``data/models/`` on first use.
* **Legacy solutions API** (``mp.solutions.pose``) — used when present.

When MediaPipe is unavailable (or the model can't be fetched) the tracker
reports no detections and the pipeline falls back to motion-only behaviour.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

import numpy as np

from app.utils.logging import get_logger

log = get_logger(__name__)

try:
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    mp = None  # type: ignore[assignment]
    MEDIAPIPE_AVAILABLE = False

_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_POSE_MODEL_PATH = Path("data/models/pose_landmarker_lite.task")

# Landmark indices (MediaPipe Pose, 33-point model).
_NOSE = 0
_LEFT_SHOULDER, _RIGHT_SHOULDER = 11, 12
_LEFT_HIP, _RIGHT_HIP = 23, 24
_VISIBILITY_THRESHOLD = 0.5


@dataclass(frozen=True)
class PoseObservation:
    """One pose reading. Coordinates are normalised to [0, 1] of the frame."""

    detected: bool
    cx: float = 0.5
    cy: float = 0.5
    bbox_area: float = 0.0     # fraction of frame area covered by the landmark bbox
    bbox_height: float = 0.0   # normalised bbox height (used for crop mode fitting)
    confidence: float = 0.0


NOT_DETECTED = PoseObservation(detected=False)


class _Backend(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> PoseObservation: ...
    def close(self) -> None: ...


class PoseTracker:
    """Stateful (video-mode) pose detector; safe to use when MediaPipe is absent."""

    def __init__(self, model_complexity: int = 1) -> None:
        self._backend: _Backend | None = None
        if not MEDIAPIPE_AVAILABLE:
            log.warning("mediapipe not installed; pose tracking disabled")
            return
        if hasattr(mp, "solutions"):
            try:
                self._backend = _LegacyBackend(model_complexity)
                return
            except Exception as exc:
                log.warning("legacy mediapipe backend failed", error=str(exc))
        try:
            self._backend = _TasksBackend()
        except Exception as exc:
            hint = ""
            if "libGL" in str(exc) or "libEGL" in str(exc):
                hint = (
                    " (missing system GL libraries — install with: "
                    "sudo apt-get install -y libgl1 libgles2 libegl1 libglib2.0-0)"
                )
            log.warning(
                "mediapipe tasks backend unavailable; pose disabled" + hint,
                error=str(exc),
            )

    @property
    def available(self) -> bool:
        return self._backend is not None

    def process(self, frame_bgr: np.ndarray) -> PoseObservation:
        """Run pose detection on a BGR frame and summarise the result."""
        if self._backend is None:
            return NOT_DETECTED
        try:
            return self._backend.detect(frame_bgr)
        except Exception as exc:
            log.warning("pose inference failed on frame", error=str(exc))
            return NOT_DETECTED

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class _LegacyBackend:
    """mediapipe <= 0.10.14 style ``mp.solutions.pose`` backend."""

    def __init__(self, model_complexity: int) -> None:
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr: np.ndarray) -> PoseObservation:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        result = self._pose.process(rgb)
        landmarks = getattr(result, "pose_landmarks", None)
        if landmarks is None:
            return NOT_DETECTED
        return summarize_landmarks(
            [(lm.x, lm.y, lm.visibility) for lm in landmarks.landmark]
        )

    def close(self) -> None:
        self._pose.close()


class _TasksBackend:
    """mediapipe Tasks API (``PoseLandmarker``) backend, VIDEO running mode."""

    _FRAME_STEP_MS = 33  # synthetic monotonic timestamps for detect_for_video

    def __init__(self) -> None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        model_path = _ensure_pose_model()
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._timestamp_ms = 0
        log.info("mediapipe tasks pose backend ready", model=str(model_path))

    def detect(self, frame_bgr: np.ndarray) -> PoseObservation:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += self._FRAME_STEP_MS
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)
        poses: list[Any] = getattr(result, "pose_landmarks", None) or []
        if not poses:
            return NOT_DETECTED
        # num_poses=1: take the single (most prominent) detected person.
        landmarks = poses[0]
        return summarize_landmarks(
            [(lm.x, lm.y, _lm_visibility(lm)) for lm in landmarks]
        )

    def close(self) -> None:
        self._landmarker.close()


def _lm_visibility(lm: Any) -> float:
    """Tasks-API landmarks may carry visibility and/or presence; use the best."""
    visibility = getattr(lm, "visibility", None)
    presence = getattr(lm, "presence", None)
    candidates = [v for v in (visibility, presence) if isinstance(v, float) and v > 0]
    return max(candidates) if candidates else 1.0


def _ensure_pose_model() -> Path:
    """Return the pose model path, downloading it on first use."""
    if _POSE_MODEL_PATH.is_file() and _POSE_MODEL_PATH.stat().st_size > 0:
        return _POSE_MODEL_PATH
    _POSE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading pose model", url=_POSE_MODEL_URL)
    tmp = _POSE_MODEL_PATH.with_suffix(".download")
    urllib.request.urlretrieve(_POSE_MODEL_URL, tmp)  # noqa: S310 - fixed https URL
    tmp.replace(_POSE_MODEL_PATH)
    log.info("pose model downloaded", path=str(_POSE_MODEL_PATH),
             size_kb=_POSE_MODEL_PATH.stat().st_size // 1024)
    return _POSE_MODEL_PATH


def summarize_landmarks(landmarks: list[tuple[float, float, float]]) -> PoseObservation:
    """Convert raw ``(x, y, visibility)`` landmarks into a PoseObservation.

    The dancer centre is a weighted blend of the torso (shoulder/hip midpoint,
    the most stable anchor) and the face; the bbox covers all visible points.
    Split out from :class:`PoseTracker` so it is unit-testable without
    MediaPipe installed.
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    visible = pts[pts[:, 2] >= _VISIBILITY_THRESHOLD]
    if visible.shape[0] < 4:
        return NOT_DETECTED

    def _point(idx: int) -> np.ndarray | None:
        if idx < pts.shape[0] and pts[idx, 2] >= _VISIBILITY_THRESHOLD:
            return pts[idx, :2]
        return None

    anchors: list[tuple[np.ndarray, float]] = []
    shoulders = [p for p in (_point(_LEFT_SHOULDER), _point(_RIGHT_SHOULDER)) if p is not None]
    hips = [p for p in (_point(_LEFT_HIP), _point(_RIGHT_HIP)) if p is not None]
    if shoulders:
        anchors.append((np.mean(shoulders, axis=0), 0.4))
    if hips:
        anchors.append((np.mean(hips, axis=0), 0.4))
    nose = _point(_NOSE)
    if nose is not None:
        anchors.append((nose, 0.2))
    if not anchors:
        anchors.append((visible[:, :2].mean(axis=0), 1.0))

    total_w = sum(w for _, w in anchors)
    center = sum(p * w for p, w in anchors) / total_w

    x0, y0 = visible[:, 0].min(), visible[:, 1].min()
    x1, y1 = visible[:, 0].max(), visible[:, 1].max()
    x0, y0 = max(0.0, float(x0)), max(0.0, float(y0))
    x1, y1 = min(1.0, float(x1)), min(1.0, float(y1))
    width, height = max(0.0, x1 - x0), max(0.0, y1 - y0)

    return PoseObservation(
        detected=True,
        cx=float(np.clip(center[0], 0.0, 1.0)),
        cy=float(np.clip(center[1], 0.0, 1.0)),
        bbox_area=width * height,
        bbox_height=height,
        confidence=float(visible[:, 2].mean()),
    )
