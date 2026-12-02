"""Standing Leg Raises: per-repetition segmentation and rep-window features.

A rep is one leg lifting out to the side and coming back, so that leg's lateral
ankle-to-hip distance rises during a rep. Reps are found with the same tracker the
other per-rep workouts use, then each finished rep is judged once, so feedback
arrives after the rep, like the squat.

The raised leg is always treated as the "left" leg (the rep is mirrored when the
right leg was raised). That makes the model judge the form of the raise itself and
removes any link between *which* leg was raised and the label.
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
from .synthetic import mirror_features

LEG_RAISE_LIFT = LiftConfig(enter=0.25, large_excursion=0.50, max_seconds=8.0)

_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
_LEFT_LATERAL = _INDEX["left_ankle_lateral"]
_RIGHT_LATERAL = _INDEX["right_ankle_lateral"]
_LEFT_KNEE_ANGLE = _INDEX["left_knee_angle"]
_LEFT_HIP_ANGLE = _INDEX["left_hip_angle"]
_LEFT_BODY = _INDEX["left_body_side_angle"]
_LEFT_KNEE_HEIGHT = _INDEX["left_knee_height"]
_TORSO_LEAN = _INDEX["torso_lean_x"]
_TORSO_LEAN_Z = _INDEX["torso_lean_z"]
_SHOULDER_TILT = _INDEX["shoulder_tilt"]
_HIP_TILT = _INDEX["hip_tilt"]

LEG_RAISE_BASE_FEATURE_NAMES: tuple[str, ...] = MARCH_BASE_FEATURE_NAMES
LEG_RAISE_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "rep_duration",
    "raise_peak",
    "raise_range",
    "other_leg_peak",
    "raised_knee_min_deg",
    "raised_hip_min_deg",
    "raised_body_min_deg",
    "raised_knee_height_max",
    "torso_lean_mean",
    "torso_lean_range",
    "torso_lean_peak_abs",
    "torso_lean_z_range",
    "shoulder_tilt_range",
    "hip_tilt_range",
)
LEG_RAISE_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{statistic}__{name}" for statistic in _STATISTICS for name in LEG_RAISE_BASE_FEATURE_NAMES)
    + LEG_RAISE_EXTRA_FEATURE_NAMES
)


def lateral(features: Sequence[float]) -> tuple[float, float]:
    """(left, right) signals from one frame's features; higher means that leg is further out."""
    return float(features[_LEFT_LATERAL]), float(features[_RIGHT_LATERAL])


def window_vector(rows: Sequence[Sequence[float]], timestamps_s: Sequence[float]) -> np.ndarray:
    """Side-invariant feature vector for one leg-raise repetition."""
    matrix = np.asarray(rows, dtype=np.float32)
    times = np.asarray(timestamps_s, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES) or matrix.shape[0] < MIN_WINDOW_SAMPLES:
        raise ValueError(
            f"A leg-raise window needs at least {MIN_WINDOW_SAMPLES} rows of {len(FEATURE_NAMES)} features."
        )
    if matrix[:, _RIGHT_LATERAL].max() > matrix[:, _LEFT_LATERAL].max():
        matrix = mirror_features(matrix)

    raised, other = matrix[:, _LEFT_LATERAL], matrix[:, _RIGHT_LATERAL]
    lean = matrix[:, _TORSO_LEAN]
    selected = matrix[:, _BASE_INDEXES]
    statistics = np.concatenate(
        (selected.mean(axis=0), selected.std(axis=0), selected.min(axis=0), selected.max(axis=0))
    )
    extra = np.asarray(
        [
            float(times[-1] - times[0]),
            float(raised.max()),
            float(np.ptp(raised)),
            float(other.max()),
            float(matrix[:, _LEFT_KNEE_ANGLE].min() * 180.0),
            float(matrix[:, _LEFT_HIP_ANGLE].min() * 180.0),
            float(matrix[:, _LEFT_BODY].min() * 180.0),
            float(matrix[:, _LEFT_KNEE_HEIGHT].max()),
            float(lean.mean()),
            float(np.ptp(lean)),
            float(np.abs(lean).max()),
            float(np.ptp(matrix[:, _TORSO_LEAN_Z])),
            float(np.ptp(matrix[:, _SHOULDER_TILT])),
            float(np.ptp(matrix[:, _HIP_TILT])),
        ],
        dtype=np.float32,
    )
    return np.concatenate((statistics, extra)).astype(np.float32)
