"""Label-preserving synthetic augmentation of recorded pose-feature frames.

Every synthetic sample is derived from a real recorded frame sequence.  Rigid
and mild non-rigid changes (mirroring, camera roll/yaw, body proportions,
landmark jitter) are applied to the stored normalized landmarks, and every
landmark-derived feature is recomputed exactly.  Joint angles and torso lean
were computed from MediaPipe world landmarks that the dataset does not store,
so they are carried over from the real frame with small perturbations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import (
    ANGLE_FEATURE_NAMES,
    DERIVED_FEATURE_NAMES,
    FEATURE_NAMES,
    LANDMARK_FEATURE_NAMES,
    LEFT_ANKLE, LEFT_ELBOW, LEFT_HIP, LEFT_KNEE, LEFT_SHOULDER, LEFT_WRIST,
    RIGHT_ANKLE, RIGHT_ELBOW, RIGHT_HIP, RIGHT_KNEE, RIGHT_SHOULDER, RIGHT_WRIST,
)

SYNTHETIC_PREFIX = "synthetic|"

_N_LANDMARK = len(LANDMARK_FEATURE_NAMES)
_N_ANGLE = len(ANGLE_FEATURE_NAMES)
_A0, _D0 = _N_LANDMARK, _N_LANDMARK + _N_ANGLE
_D = {name: index for index, name in enumerate(DERIVED_FEATURE_NAMES)}
_A = {name: index for index, name in enumerate(ANGLE_FEATURE_NAMES)}

# MediaPipe left/right landmark pairs (the nose, index 0, is on the midline).
_MIRROR_PERMUTATION = np.arange(33)
for _left, _right in (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
):
    _MIRROR_PERMUTATION[[_left, _right]] = _MIRROR_PERMUTATION[[_right, _left]]
_ANGLE_MIRROR = np.arange(_N_ANGLE).reshape(-1, 2)[:, ::-1].reshape(-1)
_DERIVED_SWAPS = (
    ("left_knee_height", "right_knee_height"),
    ("left_ankle_lateral", "right_ankle_lateral"),
    ("left_elbow_knee_distance", "right_elbow_knee_distance"),
    ("left_elbow_cross_knee_distance", "right_elbow_cross_knee_distance"),
    ("left_wrist_travel", "right_wrist_travel"),
)


def is_synthetic(identifier: str) -> bool:
    return str(identifier).startswith(SYNTHETIC_PREFIX)


def parent_of(identifier: str) -> str:
    """Return the real source id a synthetic id was derived from (or the id itself)."""
    text = str(identifier)
    if text.startswith(SYNTHETIC_PREFIX):
        return text.split("|")[1]
    return text


def synthetic_id(parent: str, variant: int) -> str:
    return f"{SYNTHETIC_PREFIX}{parent}|{variant}"


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    mirror_probability: float = 0.5
    scale_sigma: tuple[float, float, float] = (0.05, 0.05, 0.10)
    roll_sigma_degrees: float = 3.0
    yaw_sigma_degrees: float = 6.0
    landmark_jitter: float = 0.006
    visibility_jitter: float = 0.03
    angle_bias_sigma: float = 0.006  # per-variant, in angle/180 units (~1.1 degrees)
    angle_noise_sigma: float = 0.003  # per-frame (~0.5 degrees)


def _split(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        matrix[:, :_N_LANDMARK].reshape(len(matrix), 33, 4).copy(),
        matrix[:, _A0:_D0].copy(),
        matrix[:, _D0:].copy(),
    )


def _normalize(points: np.ndarray) -> np.ndarray:
    """Vectorized twin of features.normalize_landmarks (hip-centred, torso-scaled)."""
    xyz = points[..., :3]
    center = (xyz[:, LEFT_HIP] + xyz[:, RIGHT_HIP]) / 2.0
    shoulder_mid = (xyz[:, LEFT_SHOULDER] + xyz[:, RIGHT_SHOULDER]) / 2.0
    scale = np.maximum.reduce(
        [
            np.linalg.norm(xyz[:, LEFT_SHOULDER] - xyz[:, RIGHT_SHOULDER], axis=1),
            np.linalg.norm(xyz[:, LEFT_HIP] - xyz[:, RIGHT_HIP], axis=1),
            np.linalg.norm(shoulder_mid - center, axis=1),
            np.full(len(points), 1e-6),
        ]
    )
    result = points.copy()
    result[..., :3] = (xyz - center[:, None, :]) / scale[:, None, None]
    result[..., 3] = np.clip(points[..., 3], 0.0, 1.0)
    return result


def _distance(points: np.ndarray, first: int, second: int) -> np.ndarray:
    return np.linalg.norm(points[:, first, :3] - points[:, second, :3], axis=1)


def _torso(points: np.ndarray) -> np.ndarray:
    return (points[:, LEFT_SHOULDER, :3] + points[:, RIGHT_SHOULDER, :3]) / 2.0 - (
        points[:, LEFT_HIP, :3] + points[:, RIGHT_HIP, :3]
    ) / 2.0


def _image_derived(points: np.ndarray, derived: np.ndarray) -> None:
    """Recompute, in place, every derived feature that comes from image landmarks."""
    d = _D
    derived[:, d["shoulder_width"]] = _distance(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    derived[:, d["hip_width"]] = _distance(points, LEFT_HIP, RIGHT_HIP)
    derived[:, d["knee_width"]] = _distance(points, LEFT_KNEE, RIGHT_KNEE)
    derived[:, d["ankle_width"]] = _distance(points, LEFT_ANKLE, RIGHT_ANKLE)
    derived[:, d["shoulder_tilt"]] = points[:, LEFT_SHOULDER, 1] - points[:, RIGHT_SHOULDER, 1]
    derived[:, d["hip_tilt"]] = points[:, LEFT_HIP, 1] - points[:, RIGHT_HIP, 1]
    derived[:, d["left_knee_height"]] = points[:, LEFT_HIP, 1] - points[:, LEFT_KNEE, 1]
    derived[:, d["right_knee_height"]] = points[:, RIGHT_HIP, 1] - points[:, RIGHT_KNEE, 1]
    derived[:, d["left_ankle_lateral"]] = np.abs(points[:, LEFT_ANKLE, 0] - points[:, LEFT_HIP, 0])
    derived[:, d["right_ankle_lateral"]] = np.abs(points[:, RIGHT_ANKLE, 0] - points[:, RIGHT_HIP, 0])
    derived[:, d["left_elbow_knee_distance"]] = _distance(points, LEFT_ELBOW, LEFT_KNEE)
    derived[:, d["right_elbow_knee_distance"]] = _distance(points, RIGHT_ELBOW, RIGHT_KNEE)
    derived[:, d["left_elbow_cross_knee_distance"]] = _distance(points, LEFT_ELBOW, RIGHT_KNEE)
    derived[:, d["right_elbow_cross_knee_distance"]] = _distance(points, RIGHT_ELBOW, LEFT_KNEE)
    derived[:, d["left_wrist_travel"]] = _distance(points, LEFT_WRIST, LEFT_HIP)
    derived[:, d["right_wrist_travel"]] = _distance(points, RIGHT_WRIST, RIGHT_HIP)
    derived[:, d["mean_visibility"]] = points[:, :, 3].mean(axis=1)
    derived[:, d["lower_body_visibility"]] = points[
        :, [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE], 3
    ].mean(axis=1)


def _rotation(roll: float, yaw: float) -> np.ndarray:
    cr, sr, cy, sy = np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
    roll_matrix = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    yaw_matrix = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return yaw_matrix @ roll_matrix


MIRROR_ONLY = AugmentationConfig(
    scale_sigma=(0.0, 0.0, 0.0),
    roll_sigma_degrees=0.0,
    yaw_sigma_degrees=0.0,
    landmark_jitter=0.0,
    visibility_jitter=0.0,
    angle_bias_sigma=0.0,
    angle_noise_sigma=0.0,
)


def mirror_features(features: np.ndarray) -> np.ndarray:
    """Exact left/right mirror of an ``(n, len(FEATURE_NAMES))`` frame sequence."""
    return augment_sequence(features, np.random.default_rng(0), MIRROR_ONLY, mirror=True)


_X = {index: index * 4 for index in range(33)}  # column of landmark ``index``'s normalized x
FACING_MIN_SCORE = 0.5


def facing_scores(features: np.ndarray) -> np.ndarray:
    """Per frame: + when the body faces image-right, - when it faces image-left (range -2..2).

    Two independent cues vote: the nose sits in front of the shoulders, and the toes in
    front of the heels. Facing the camera both cues are ~0, so the score is ~0.
    """
    matrix = np.asarray(features, dtype=np.float64)
    nose = matrix[:, _X[0]] - (matrix[:, _X[LEFT_SHOULDER]] + matrix[:, _X[RIGHT_SHOULDER]]) / 2.0
    toes = (matrix[:, _X[31]] - matrix[:, _X[29]]) + (matrix[:, _X[32]] - matrix[:, _X[30]])
    return np.sign(nose) + np.sign(toes)


def face_right(features: np.ndarray, per_frame: bool = False) -> tuple[np.ndarray, bool]:
    """Mirror a side-view sequence so the person faces image-right.

    Side-on, which way the person faces flips the sign of every forward/backward
    measurement (torso lean, knee travel), so "leaning forward" would look like two
    opposite things to a model. Returns ``(matrix, known)``; ``known`` is False when the
    direction is unclear (for example a front view) and nothing was changed.
    ``per_frame`` decides each frame on its own (single-frame models).
    """
    matrix = np.asarray(features, dtype=np.float32)
    scores = facing_scores(matrix)
    if per_frame:
        flip = scores <= -FACING_MIN_SCORE
        if flip.any():
            matrix = matrix.copy()
            matrix[flip] = mirror_features(matrix[flip])
        return matrix, bool(np.all(np.abs(scores) >= FACING_MIN_SCORE))
    score = float(scores.mean()) if scores.size else 0.0
    if abs(score) < FACING_MIN_SCORE:
        return matrix, False
    return (mirror_features(matrix) if score < 0 else matrix), True


def augment_sequence(
    features: np.ndarray,
    rng: np.random.Generator,
    config: AugmentationConfig = AugmentationConfig(),
    mirror: bool | None = None,
) -> np.ndarray:
    """Return an augmented copy of an ``(n, len(FEATURE_NAMES))`` frame sequence.

    Subject/camera parameters (mirroring, proportions, roll, yaw, angle bias) are
    drawn once and shared by all frames, so the sequence stays temporally coherent.
    """
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected (n, {len(FEATURE_NAMES)}) features, received {matrix.shape}.")
    points, angles, derived = _split(matrix)
    do_mirror = bool(rng.random() < config.mirror_probability) if mirror is None else mirror

    if do_mirror:
        points = points[:, _MIRROR_PERMUTATION]
        points[..., 0] *= -1.0
        angles = angles[:, _ANGLE_MIRROR]
        derived[:, _D["torso_lean_x"]] *= -1.0
    before = _torso(points)

    scale = 1.0 + rng.normal(0.0, config.scale_sigma, size=3)
    rotation = _rotation(
        np.radians(rng.normal(0.0, config.roll_sigma_degrees)),
        np.radians(rng.normal(0.0, config.yaw_sigma_degrees)),
    )
    points[..., :3] = (points[..., :3] * scale) @ rotation.T
    points[..., :3] += rng.normal(0.0, config.landmark_jitter, size=points[..., :3].shape)
    points[..., 3] += rng.normal(0.0, config.visibility_jitter, size=points[..., 3].shape)
    points = _normalize(points)

    _image_derived(points, derived)
    after = _torso(points)
    derived[:, _D["torso_lean_x"]] += after[:, 0] - before[:, 0]
    derived[:, _D["torso_lean_z"]] += after[:, 2] - before[:, 2]

    angles = angles + rng.normal(0.0, config.angle_bias_sigma, size=(1, _N_ANGLE))
    angles = np.clip(angles + rng.normal(0.0, config.angle_noise_sigma, size=angles.shape), 0.0, 1.0)
    derived[:, _D["knee_angle_asymmetry"]] = np.abs(angles[:, _A["left_knee_angle"]] - angles[:, _A["right_knee_angle"]])
    derived[:, _D["hip_angle_asymmetry"]] = np.abs(angles[:, _A["left_hip_angle"]] - angles[:, _A["right_hip_angle"]])
    derived[:, _D["elbow_angle_asymmetry"]] = np.abs(angles[:, _A["left_elbow_angle"]] - angles[:, _A["right_elbow_angle"]])

    output = np.concatenate((points.reshape(len(points), -1), angles, derived), axis=1)
    return output.astype(np.float32)
