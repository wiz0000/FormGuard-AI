"""Static Lunges: per-repetition segmentation and rep-window features.

A lunge rep is the most-bent knee dipping and recovering, so depth (``1 - knee
angle / 180`` of the more-bent knee) rises during a rep. Reps are found with the
same tracker March and Side Crunches use, then each finished rep is judged once,
so feedback arrives after the rep. A rep that never gets low enough ("too high")
is still a rep: it is detected and judged instead of being ignored.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .features import FEATURE_NAMES
from .march import (
    MARCH_BASE_FEATURE_NAMES,
    MIN_WINDOW_SAMPLES,
    LiftConfig,
    _BASE_INDEXES,
    _STATISTICS,
)
from .synthetic import face_right, mirror_features

# One limb's signal, so no opposite-side suppression (large_excursion is unreachable).
LUNGE_LIFT = LiftConfig(enter=0.08, min_seconds=0.4, max_seconds=8.0, large_excursion=10.0)

_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
_LEFT_KNEE = _INDEX["left_knee_angle"]
_RIGHT_KNEE = _INDEX["right_knee_angle"]
_SIDE = {
    side: (_INDEX[f"{side}_knee_angle"], _INDEX[f"{side}_hip_angle"], _INDEX[f"{side}_body_side_angle"],
           _INDEX[f"{side}_knee_height"])
    for side in ("left", "right")
}
_TORSO_LEAN = _INDEX["torso_lean_x"]
_TORSO_LEAN_Z = _INDEX["torso_lean_z"]

LUNGE_BASE_FEATURE_NAMES: tuple[str, ...] = MARCH_BASE_FEATURE_NAMES
LUNGE_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "rep_duration",
    "front_knee_min_deg",
    "back_knee_min_deg",
    "front_knee_range_deg",
    "back_knee_range_deg",
    "front_hip_min_deg",
    "front_body_min_deg",
    "front_knee_height_max",
    "torso_lean_range",
    "torso_lean_z_range",
)
LUNGE_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{statistic}__{name}" for statistic in _STATISTICS for name in LUNGE_BASE_FEATURE_NAMES)
    + LUNGE_EXTRA_FEATURE_NAMES
)


def depth(features: Sequence[float]) -> tuple[float, float]:
    """(depth, nan): one signal for the tracker, rising as the more-bent knee bends."""
    return 1.0 - min(float(features[_LEFT_KNEE]), float(features[_RIGHT_KNEE])), float("nan")


def window_vector(rows: Sequence[Sequence[float]], timestamps_s: Sequence[float]) -> np.ndarray:
    """Direction- and side-invariant feature vector for one lunge repetition.

    The window is mirrored so the person faces image-right; then a forward torso lean
    always has the same sign, whichever way the camera saw them. (Mirroring by the
    front knee instead flipped the lean's sign from rep to rep, because side-on the
    two legs' left/right labels are unreliable.) When the facing direction cannot be
    read (a front view), the more-bent knee's side is mirrored to "left" instead.
    The "front" leg is always the more-bent one.
    """
    matrix = np.asarray(rows, dtype=np.float32)
    times = np.asarray(timestamps_s, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES) or matrix.shape[0] < MIN_WINDOW_SAMPLES:
        raise ValueError(f"A lunge window needs at least {MIN_WINDOW_SAMPLES} rows of {len(FEATURE_NAMES)} features.")
    matrix, facing_known = face_right(matrix)
    if not facing_known and matrix[:, _RIGHT_KNEE].min() < matrix[:, _LEFT_KNEE].min():
        matrix = mirror_features(matrix)

    front_side, back_side = (
        ("right", "left") if matrix[:, _RIGHT_KNEE].min() < matrix[:, _LEFT_KNEE].min() else ("left", "right")
    )
    front_knee, front_hip, front_body, front_height = _SIDE[front_side]
    front, back = matrix[:, front_knee] * 180.0, matrix[:, _SIDE[back_side][0]] * 180.0
    selected = matrix[:, _BASE_INDEXES]
    statistics = np.concatenate(
        (selected.mean(axis=0), selected.std(axis=0), selected.min(axis=0), selected.max(axis=0))
    )
    extra = np.asarray(
        [
            float(times[-1] - times[0]),
            float(front.min()),
            float(back.min()),
            float(np.ptp(front)),
            float(np.ptp(back)),
            float(matrix[:, front_hip].min() * 180.0),
            float(matrix[:, front_body].min() * 180.0),
            float(matrix[:, front_height].max()),
            float(np.ptp(matrix[:, _TORSO_LEAN])),
            float(np.ptp(matrix[:, _TORSO_LEAN_Z])),
        ],
        dtype=np.float32,
    )
    return np.concatenate((statistics, extra)).astype(np.float32)
