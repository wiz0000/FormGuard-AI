"""Batch video-to-dataset extraction with dynamic repetition segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .config import POSE_MODEL_PATH
from .dataset import DatasetWriter, LabeledFrame
from .features import FEATURE_NAMES, extract_feature_map
from .pose import PoseDetector


@dataclass(frozen=True, slots=True)
class RepWindow:
    start_index: int
    end_index: int
    bottom_index: int


@dataclass(frozen=True, slots=True)
class VideoExtractionResult:
    video: str
    label: str
    sampled_frames: int
    pose_frames: int
    repetitions: int
    saved_rows: int
    knee_angle_high: float
    knee_angle_low: float


def _median_smooth(values: Sequence[float], radius: int = 2) -> np.ndarray:
    source = np.asarray(values, dtype=float)
    if source.size == 0:
        return source
    return np.asarray(
        [np.median(source[max(0, index - radius) : min(source.size, index + radius + 1)]) for index in range(source.size)],
        dtype=float,
    )


def detect_dynamic_repetitions(
    timestamps_ms: Sequence[int],
    knee_angles: Sequence[float],
    minimum_excursion_degrees: float = 12.0,
) -> tuple[list[RepWindow], float, float]:
    """Segment squat cycles using per-video dynamic knee-angle thresholds.

    Dynamic thresholds allow shallow and deep squats to be segmented without
    assigning posture labels from those same thresholds.
    """
    if len(timestamps_ms) != len(knee_angles):
        raise ValueError("timestamps and knee_angles must have the same length")
    if len(knee_angles) < 8:
        return [], 0.0, 0.0
    timestamps = np.asarray(timestamps_ms, dtype=int)
    smoothed = _median_smooth(knee_angles)
    high = float(np.percentile(smoothed, 85))
    low = float(np.percentile(smoothed, 10))
    excursion = high - low
    if excursion < minimum_excursion_degrees:
        return [], high, low

    enter_threshold = low + 0.72 * excursion
    bottom_threshold = low + 0.42 * excursion
    windows: list[RepWindow] = []
    phase = "standing"
    start_index = 0
    bottom_index = 0
    reached_bottom = False

    for index, angle in enumerate(smoothed):
        if phase == "standing" and angle < enter_threshold:
            start_index = max(0, index - 2)
            bottom_index = index
            reached_bottom = angle <= bottom_threshold
            phase = "moving"
            continue
        if phase != "moving":
            continue
        if angle < smoothed[bottom_index]:
            bottom_index = index
        reached_bottom = reached_bottom or angle <= bottom_threshold
        elapsed_ms = int(timestamps[index] - timestamps[start_index])
        if reached_bottom and angle >= enter_threshold:
            end_index = min(len(smoothed) - 1, index + 2)
            duration_ms = int(timestamps[end_index] - timestamps[start_index])
            if 600 <= duration_ms <= 8000:
                windows.append(RepWindow(start_index, end_index, bottom_index))
            phase = "standing"
            reached_bottom = False
        elif elapsed_ms > 8000:
            phase = "standing"
            reached_bottom = False

    if phase == "moving" and reached_bottom:
        end_index = len(smoothed) - 1
        duration_ms = int(timestamps[end_index] - timestamps[start_index])
        if 600 <= duration_ms <= 8000:
            windows.append(RepWindow(start_index, end_index, bottom_index))
    return windows, high, low


def extract_labeled_video(
    video_path: str | Path,
    workout: str,
    label: str,
    dataset_path: str | Path,
    sample_fps: float = 10.0,
    bottom_radius: int = 3,
) -> VideoExtractionResult:
    """Extract sampled pose features and save each detected cycle as one repetition."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for batch extraction.") from exc

    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_fps = source_fps if np.isfinite(source_fps) and source_fps > 1.0 else 30.0
    sample_step = max(1, int(round(source_fps / sample_fps)))
    sampled_frames = 0
    pose_frames: list[LabeledFrame] = []
    knee_angles: list[float] = []
    frame_index = -1

    try:
        with PoseDetector(POSE_MODEL_PATH) as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index % sample_step:
                    continue
                sampled_frames += 1
                timestamp_ms = int(round(frame_index * 1000.0 / source_fps))
                pose = detector.detect(frame, timestamp_ms)
                if not pose.found:
                    continue
                feature_map = extract_feature_map(
                    pose.landmarks or (), pose.world_landmarks, aspect=frame.shape[1] / max(frame.shape[0], 1)
                )
                features = tuple(float(feature_map[name]) for name in FEATURE_NAMES)
                left_knee = feature_map["left_knee_angle"] * 180.0
                right_knee = feature_map["right_knee_angle"] * 180.0
                pose_frames.append(LabeledFrame(frame_index, timestamp_ms, features))
                knee_angles.append((left_knee + right_knee) / 2.0)
    finally:
        capture.release()

    timestamps = [frame.timestamp_ms for frame in pose_frames]
    windows, high, low = detect_dynamic_repetitions(timestamps, knee_angles)
    saved_rows = 0
    saved_repetitions = 0
    writer = DatasetWriter(dataset_path)
    for window in windows:
        selection_start = max(window.start_index, window.bottom_index - bottom_radius)
        selection_end = min(window.end_index, window.bottom_index + bottom_radius)
        frames = pose_frames[selection_start : selection_end + 1]
        if len(frames) < 5:
            continue
        _, count = writer.append_repetition(workout, label, video_path.name, frames)
        saved_rows += count
        saved_repetitions += 1
    return VideoExtractionResult(
        video=video_path.name,
        label=label,
        sampled_frames=sampled_frames,
        pose_frames=len(pose_frames),
        repetitions=saved_repetitions,
        saved_rows=saved_rows,
        knee_angle_high=high,
        knee_angle_low=low,
    )


def generate_batch_dataset(
    assignments: Sequence[tuple[Path, str]],
    workout: str,
    dataset_path: str | Path,
    sample_fps: float = 10.0,
    bottom_radius: int = 3,
    progress: Callable[[int, int, Path, str], None] | None = None,
) -> list[VideoExtractionResult]:
    results: list[VideoExtractionResult] = []
    total = len(assignments)
    for index, (video, label) in enumerate(assignments, start=1):
        if progress:
            progress(index, total, video, label)
        results.append(extract_labeled_video(video, workout, label, dataset_path, sample_fps, bottom_radius))
    return results
