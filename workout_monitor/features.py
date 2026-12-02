"""Pose landmark normalization and biomechanical feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class PosePoint:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


# MediaPipe Pose landmark indexes.
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT, RIGHT_FOOT = 31, 32


ANGLE_TRIPLETS: tuple[tuple[str, int, int, int], ...] = (
    ("left_elbow_angle", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    ("right_elbow_angle", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ("left_shoulder_angle", LEFT_ELBOW, LEFT_SHOULDER, LEFT_HIP),
    ("right_shoulder_angle", RIGHT_ELBOW, RIGHT_SHOULDER, RIGHT_HIP),
    ("left_hip_angle", LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
    ("right_hip_angle", RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
    ("left_knee_angle", LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    ("right_knee_angle", RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    ("left_ankle_angle", LEFT_KNEE, LEFT_ANKLE, LEFT_FOOT),
    ("right_ankle_angle", RIGHT_KNEE, RIGHT_ANKLE, RIGHT_FOOT),
    ("left_body_side_angle", LEFT_SHOULDER, LEFT_HIP, LEFT_ANKLE),
    ("right_body_side_angle", RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE),
    ("left_arm_torso_angle", LEFT_WRIST, LEFT_SHOULDER, LEFT_HIP),
    ("right_arm_torso_angle", RIGHT_WRIST, RIGHT_SHOULDER, RIGHT_HIP),
)


DERIVED_FEATURE_NAMES: tuple[str, ...] = (
    "shoulder_width",
    "hip_width",
    "knee_width",
    "ankle_width",
    "shoulder_tilt",
    "hip_tilt",
    "torso_lean_x",
    "torso_lean_z",
    "left_knee_height",
    "right_knee_height",
    "left_ankle_lateral",
    "right_ankle_lateral",
    "left_elbow_knee_distance",
    "right_elbow_knee_distance",
    "left_elbow_cross_knee_distance",
    "right_elbow_cross_knee_distance",
    "left_wrist_travel",
    "right_wrist_travel",
    "knee_angle_asymmetry",
    "hip_angle_asymmetry",
    "elbow_angle_asymmetry",
    "mean_visibility",
    "lower_body_visibility",
)


LANDMARK_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"landmark_{index}_{axis}"
    for index in range(33)
    for axis in ("x", "y", "z", "visibility")
)
ANGLE_FEATURE_NAMES: tuple[str, ...] = tuple(name for name, *_ in ANGLE_TRIPLETS)
FEATURE_NAMES: tuple[str, ...] = (
    LANDMARK_FEATURE_NAMES + ANGLE_FEATURE_NAMES + DERIVED_FEATURE_NAMES
)

# Squat classification should be driven by normalized trunk/lower-body geometry,
# not face/hand visibility or recording-specific occlusion patterns.
SQUAT_MODEL_FEATURE_NAMES: tuple[str, ...] = (
    tuple(
        f"landmark_{index}_{axis}"
        for index in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
                      LEFT_ANKLE, RIGHT_ANKLE, LEFT_HEEL, RIGHT_HEEL, LEFT_FOOT, RIGHT_FOOT)
        for axis in ("x", "y", "z")
    )
    + (
        "left_hip_angle", "right_hip_angle",
        "left_knee_angle", "right_knee_angle",
        "left_ankle_angle", "right_ankle_angle",
        "left_body_side_angle", "right_body_side_angle",
        "shoulder_width", "hip_width", "knee_width", "ankle_width",
        "shoulder_tilt", "hip_tilt", "torso_lean_x", "torso_lean_z",
        "left_knee_height", "right_knee_height",
        "left_ankle_lateral", "right_ankle_lateral",
        "knee_angle_asymmetry", "hip_angle_asymmetry",
    )
)


def _as_matrix(landmarks: Sequence[PosePoint] | Iterable[object]) -> np.ndarray:
    points = list(landmarks)
    if len(points) != 33:
        raise ValueError(f"Expected 33 MediaPipe landmarks, received {len(points)}.")
    matrix = np.asarray(
        [
            [
                float(getattr(point, "x")),
                float(getattr(point, "y")),
                float(getattr(point, "z", 0.0)),
                float(getattr(point, "visibility", 1.0)),
            ]
            for point in points
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def angle_degrees(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Return the smaller 3D joint angle ABC in degrees."""
    first = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    second = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator < 1e-9:
        return 0.0
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def normalize_landmarks(
    landmarks: Sequence[PosePoint] | Iterable[object], aspect: float = 1.0
) -> np.ndarray:
    """Center on the hips and scale by the torso for camera-distance invariance.

    MediaPipe image landmarks give x as a fraction of the frame WIDTH and y as a
    fraction of its HEIGHT, so on a portrait video a left-right distance looks about
    three times larger, relative to an up-down one, than on a landscape webcam.
    ``aspect`` = frame width / height puts x (and z, which shares x's scale) into
    height units first, so the same body gives the same features on any camera.
    """
    raw = _as_matrix(landmarks)
    if aspect != 1.0:
        raw[:, 0] *= aspect
        raw[:, 2] *= aspect
    center = (raw[LEFT_HIP, :3] + raw[RIGHT_HIP, :3]) / 2.0
    shoulder_center = (raw[LEFT_SHOULDER, :3] + raw[RIGHT_SHOULDER, :3]) / 2.0
    shoulder_width = np.linalg.norm(raw[LEFT_SHOULDER, :3] - raw[RIGHT_SHOULDER, :3])
    hip_width = np.linalg.norm(raw[LEFT_HIP, :3] - raw[RIGHT_HIP, :3])
    torso_length = np.linalg.norm(shoulder_center - center)
    scale = max(float(shoulder_width), float(hip_width), float(torso_length), 1e-6)

    normalized = raw.copy()
    normalized[:, :3] = (raw[:, :3] - center) / scale
    normalized[:, 3] = np.clip(raw[:, 3], 0.0, 1.0)
    return normalized


def _distance(points: np.ndarray, first: int, second: int) -> float:
    return float(np.linalg.norm(points[first, :3] - points[second, :3]))


def extract_feature_map(
    landmarks: Sequence[PosePoint] | Iterable[object],
    world_landmarks: Sequence[PosePoint] | Iterable[object] | None = None,
    aspect: float = 1.0,
) -> dict[str, float]:
    """Build the fixed feature schema used by labeling, training, and inference.

    ``aspect`` = the frame's width / height (see ``normalize_landmarks``); pass it for
    every camera frame or video frame so portrait and landscape footage match.
    """
    raw = _as_matrix(landmarks)
    normalized = normalize_landmarks(landmarks, aspect)
    angle_points = normalized
    if world_landmarks is not None:
        try:
            angle_points = normalize_landmarks(world_landmarks)
        except (TypeError, ValueError):
            angle_points = normalized
    output: dict[str, float] = {}

    for index in range(33):
        for offset, axis in enumerate(("x", "y", "z", "visibility")):
            output[f"landmark_{index}_{axis}"] = float(normalized[index, offset])

    angles: dict[str, float] = {}
    for name, first, vertex, last in ANGLE_TRIPLETS:
        value = angle_degrees(angle_points[first, :3], angle_points[vertex, :3], angle_points[last, :3])
        angles[name] = value
        output[name] = value / 180.0

    shoulder_mid = (angle_points[LEFT_SHOULDER, :3] + angle_points[RIGHT_SHOULDER, :3]) / 2.0
    hip_mid = (angle_points[LEFT_HIP, :3] + angle_points[RIGHT_HIP, :3]) / 2.0
    torso = shoulder_mid - hip_mid

    derived = {
        "shoulder_width": _distance(normalized, LEFT_SHOULDER, RIGHT_SHOULDER),
        "hip_width": _distance(normalized, LEFT_HIP, RIGHT_HIP),
        "knee_width": _distance(normalized, LEFT_KNEE, RIGHT_KNEE),
        "ankle_width": _distance(normalized, LEFT_ANKLE, RIGHT_ANKLE),
        "shoulder_tilt": float(normalized[LEFT_SHOULDER, 1] - normalized[RIGHT_SHOULDER, 1]),
        "hip_tilt": float(normalized[LEFT_HIP, 1] - normalized[RIGHT_HIP, 1]),
        "torso_lean_x": float(torso[0]),
        "torso_lean_z": float(torso[2]),
        "left_knee_height": float(normalized[LEFT_HIP, 1] - normalized[LEFT_KNEE, 1]),
        "right_knee_height": float(normalized[RIGHT_HIP, 1] - normalized[RIGHT_KNEE, 1]),
        "left_ankle_lateral": float(abs(normalized[LEFT_ANKLE, 0] - normalized[LEFT_HIP, 0])),
        "right_ankle_lateral": float(abs(normalized[RIGHT_ANKLE, 0] - normalized[RIGHT_HIP, 0])),
        "left_elbow_knee_distance": _distance(normalized, LEFT_ELBOW, LEFT_KNEE),
        "right_elbow_knee_distance": _distance(normalized, RIGHT_ELBOW, RIGHT_KNEE),
        "left_elbow_cross_knee_distance": _distance(normalized, LEFT_ELBOW, RIGHT_KNEE),
        "right_elbow_cross_knee_distance": _distance(normalized, RIGHT_ELBOW, LEFT_KNEE),
        "left_wrist_travel": _distance(normalized, LEFT_WRIST, LEFT_HIP),
        "right_wrist_travel": _distance(normalized, RIGHT_WRIST, RIGHT_HIP),
        "knee_angle_asymmetry": abs(angles["left_knee_angle"] - angles["right_knee_angle"]) / 180.0,
        "hip_angle_asymmetry": abs(angles["left_hip_angle"] - angles["right_hip_angle"]) / 180.0,
        "elbow_angle_asymmetry": abs(angles["left_elbow_angle"] - angles["right_elbow_angle"]) / 180.0,
        "mean_visibility": float(np.mean(raw[:, 3])),
        "lower_body_visibility": float(np.mean(raw[[LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE], 3])),
    }
    output.update({name: float(derived[name]) for name in DERIVED_FEATURE_NAMES})
    return output


def extract_feature_vector(
    landmarks: Sequence[PosePoint] | Iterable[object],
    world_landmarks: Sequence[PosePoint] | Iterable[object] | None = None,
    aspect: float = 1.0,
) -> np.ndarray:
    feature_map = extract_feature_map(landmarks, world_landmarks, aspect)
    return np.asarray([feature_map[name] for name in FEATURE_NAMES], dtype=np.float32)
