"""MediaPipe Pose Landmarker adapter and OpenCV skeleton drawing."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .features import PosePoint


POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


class PoseDependencyError(RuntimeError):
    pass


@dataclass(slots=True)
class PoseResult:
    landmarks: list[PosePoint] | None
    world_landmarks: list[PosePoint] | None = None

    @property
    def found(self) -> bool:
        return bool(self.landmarks)


class PoseDetector:
    """Synchronous VIDEO-mode detector suitable for files and worker threads."""

    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe pose model not found at {model_path}. Run `python bootstrap.py`."
            )
        # MediaPipe imports matplotlib for optional drawing helpers. Give its cache a
        # known-writable location so read-only or managed user profiles do not warn.
        matplotlib_cache = Path(tempfile.gettempdir()) / "formguard-matplotlib"
        matplotlib_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise PoseDependencyError(
                "MediaPipe is not installed. Run `python -m pip install -r requirements.txt`."
            ) from exc

        self._mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> PoseResult:
        try:
            import cv2
        except ImportError as exc:
            raise PoseDependencyError("OpenCV is not installed.") from exc

        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return PoseResult(None, None)

        landmarks = [
            PosePoint(point.x, point.y, point.z, getattr(point, "visibility", 1.0))
            for point in result.pose_landmarks[0]
        ]
        world = None
        if getattr(result, "pose_world_landmarks", None):
            world = [
                PosePoint(point.x, point.y, point.z, getattr(point, "visibility", 1.0))
                for point in result.pose_world_landmarks[0]
            ]
        return PoseResult(landmarks, world)

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class LandmarkSmoother:
    """One Euro filter with per-landmark outlier rejection and short dropout bridging.

    Raw pose landmarks occasionally jump for a frame or two, or vanish briefly.
    Filtering them keeps the skeleton overlay steady and stops those glitches
    from being counted as movement by the repetition state machines.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 6.0,
        d_cutoff: float = 1.0,
        max_jump: float = 0.08,
        max_speed: float = 4.0,
        max_reject_frames: int = 3,
        max_hold_s: float = 0.3,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.max_jump = max_jump
        self.max_speed = max_speed
        self.max_reject_frames = max_reject_frames
        self.max_hold_s = max_hold_s
        self.reset()

    def reset(self) -> None:
        self._x: Any = None
        self._dx: Any = None
        self._rejected: Any = None
        self._vis: Any = None
        self._t = 0.0
        self._last_seen = 0.0

    @staticmethod
    def _alpha(cutoff: Any, dt: float) -> Any:
        import numpy as np

        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def _output(self) -> list[PosePoint]:
        return [
            PosePoint(float(p[0]), float(p[1]), float(p[2]), float(v))
            for p, v in zip(self._x, self._vis)
        ]

    def update(self, landmarks: Sequence[PosePoint] | None, timestamp_s: float) -> list[PosePoint] | None:
        import numpy as np

        if not landmarks or len(landmarks) != 33:
            if self._x is None or timestamp_s - self._last_seen > self.max_hold_s:
                self.reset()
                return None
            return self._output()  # bridge a brief dropout with the last good pose

        raw = np.asarray([[p.x, p.y, p.z] for p in landmarks], dtype=float)
        vis = np.asarray([p.visibility for p in landmarks], dtype=float)
        if not np.all(np.isfinite(raw)):
            return self.update(None, timestamp_s)

        if self._x is None:
            self._x = raw.copy()
            self._dx = np.zeros_like(raw)
            self._rejected = np.zeros(33, dtype=int)
            self._vis = vis
            self._t = self._last_seen = timestamp_s
            return self._output()

        dt = max(timestamp_s - self._t, 1e-3)
        jump = np.linalg.norm(raw[:, :2] - self._x[:, :2], axis=1)
        outlier = (jump > self.max_jump + self.max_speed * dt) & (self._rejected < self.max_reject_frames)
        self._rejected = np.where(outlier, self._rejected + 1, 0)

        derivative = (raw - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx = a_d * derivative + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx[:, :2], axis=1, keepdims=True)
        a = self._alpha(cutoff, dt)
        filtered = a * raw + (1.0 - a) * self._x

        # A landmark that keeps "jumping" is a real move (or a lost track that
        # re-acquired), so snap to it instead of holding the old position.
        snapped = (~outlier) & (jump > self.max_jump + self.max_speed * dt)
        filtered[snapped] = raw[snapped]
        dx[snapped] = 0.0

        keep = outlier[:, None]
        self._x = np.where(keep, self._x, filtered)
        self._dx = np.where(keep, self._dx, dx)
        self._vis = vis
        self._t = self._last_seen = timestamp_s
        return self._output()


def draw_pose(frame_bgr: Any, landmarks: Sequence[PosePoint] | None) -> Any:
    """Draw a high-contrast pose overlay without the legacy solutions API."""
    if not landmarks:
        return frame_bgr
    try:
        import cv2
    except ImportError as exc:
        raise PoseDependencyError("OpenCV is not installed.") from exc

    height, width = frame_bgr.shape[:2]
    points = [(int(point.x * width), int(point.y * height)) for point in landmarks]
    for start, end in POSE_CONNECTIONS:
        if landmarks[start].visibility >= 0.35 and landmarks[end].visibility >= 0.35:
            cv2.line(frame_bgr, points[start], points[end], (74, 222, 128), 3, cv2.LINE_AA)
    for index, point in enumerate(landmarks):
        if point.visibility < 0.35:
            continue
        radius = 5 if index >= 11 else 3
        cv2.circle(frame_bgr, points[index], radius + 2, (16, 24, 40), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, points[index], radius, (96, 165, 250), -1, cv2.LINE_AA)
    return frame_bgr
