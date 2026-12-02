"""Standing Side Crunches: per-repetition segmentation and rep-window features.

A crunch is the elbow driving down toward the same-side knee, so each side's
"closeness" (the negative elbow-knee distance) rises during a rep. Reps are found
with the same tracker that March uses, then the whole rep is judged once it ends,
so feedback arrives after the rep, like the squat.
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

# Elbow-knee distance is in torso lengths and runs mostly left-right, so the
# portrait/landscape fix shrank it; thresholds (0.35 / 0.04 / 0.60 before) were rescaled
# by 0.275, the factor that best reproduces the recordings' per-video crunch counts.
CRUNCH_LIFT = LiftConfig(enter=0.096, rest_tolerance=0.011, large_excursion=0.165)

_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
_LEFT_DISTANCE = _INDEX["left_elbow_knee_distance"]
_RIGHT_DISTANCE = _INDEX["right_elbow_knee_distance"]
_LEFT_KNEE = _INDEX["left_knee_height"]
_RIGHT_KNEE = _INDEX["right_knee_height"]
_LEFT_WRIST = _INDEX["left_wrist_travel"]
_TORSO_LEAN = _INDEX["torso_lean_x"]
_SHOULDER_TILT = _INDEX["shoulder_tilt"]

CRUNCH_BASE_FEATURE_NAMES: tuple[str, ...] = MARCH_BASE_FEATURE_NAMES
CRUNCH_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "rep_duration",
    "closest_elbow_knee",
    "other_side_closest",
    "elbow_knee_range",
    "other_side_range",
    "knee_peak",
    "knee_rise",
    "other_knee_peak",
    "arm_range",
    "torso_lean_mean",
    "torso_lean_range",
    "shoulder_tilt_range",
)
CRUNCH_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{statistic}__{name}" for statistic in _STATISTICS for name in CRUNCH_BASE_FEATURE_NAMES)
    + CRUNCH_EXTRA_FEATURE_NAMES
)


def closeness(features: Sequence[float]) -> tuple[float, float]:
    """(left, right) crunch signals from one frame's feature vector; higher means closer."""
    return -float(features[_LEFT_DISTANCE]), -float(features[_RIGHT_DISTANCE])


def window_vector(rows: Sequence[Sequence[float]], timestamps_s: Sequence[float]) -> np.ndarray:
    """Side-invariant feature vector for one crunch repetition.

    Whichever side crunched is treated as the "left" side (the window is mirrored
    when the right side crunched), so one feature means "the crunching side".
    """
    matrix = np.asarray(rows, dtype=np.float32)
    times = np.asarray(timestamps_s, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES) or matrix.shape[0] < MIN_WINDOW_SAMPLES:
        raise ValueError(f"A crunch window needs at least {MIN_WINDOW_SAMPLES} rows of {len(FEATURE_NAMES)} features.")
    if matrix[:, _RIGHT_DISTANCE].min() < matrix[:, _LEFT_DISTANCE].min():
        matrix = mirror_features(matrix)

    same, other = matrix[:, _LEFT_DISTANCE], matrix[:, _RIGHT_DISTANCE]
    knee = matrix[:, _LEFT_KNEE]
    selected = matrix[:, _BASE_INDEXES]
    statistics = np.concatenate(
        (selected.mean(axis=0), selected.std(axis=0), selected.min(axis=0), selected.max(axis=0))
    )
    extra = np.asarray(
        [
            float(times[-1] - times[0]),
            float(same.min()),
            float(other.min()),
            float(np.ptp(same)),
            float(np.ptp(other)),
            float(knee.max()),
            float(np.ptp(knee)),
            float(matrix[:, _RIGHT_KNEE].max()),
            float(np.ptp(matrix[:, _LEFT_WRIST])),
            float(matrix[:, _TORSO_LEAN].mean()),
            float(np.ptp(matrix[:, _TORSO_LEAN])),
            float(np.ptp(matrix[:, _SHOULDER_TILT])),
        ],
        dtype=np.float32,
    )
    return np.concatenate((statistics, extra)).astype(np.float32)
