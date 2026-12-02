"""Standing March: per-lift segmentation and lift-window features.

A single frame cannot show whether the knees reach hip height or whether the arms
swing, so the march is judged one lift at a time, like a squat repetition. The
same ``LiftDetector`` and ``window_vector`` are used to build the training data
and to score the live camera, so the two cannot drift apart.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .features import ANGLE_FEATURE_NAMES, DERIVED_FEATURE_NAMES, FEATURE_NAMES
from .synthetic import mirror_features

LIFT_ENTER = 0.10  # knee rise (torso units) that starts a lift; below this is jitter
LIFT_EXIT_FRACTION = 0.35  # lift ends once the knee falls back this far up its excursion
REST_TOLERANCE = 0.04  # within this of the resting height still counts as resting
LIFT_MIN_SECONDS = 0.3
LIFT_MAX_SECONDS = 4.0
BASELINE_SECONDS = 4.0  # time constant for the resting-height estimate
PRE_ROLL_SECONDS = 0.25
SAMPLE_HZ = 10.0
MIN_WINDOW_SAMPLES = 4

_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}

MARCH_BASE_FEATURE_NAMES: tuple[str, ...] = (
    tuple(
        f"landmark_{index}_{axis}"
        for index in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
        for axis in ("x", "y", "z")
    )
    + tuple(ANGLE_FEATURE_NAMES)
    + tuple(name for name in DERIVED_FEATURE_NAMES if "visibility" not in name)
)
_BASE_INDEXES = np.asarray([_INDEX[name] for name in MARCH_BASE_FEATURE_NAMES], dtype=int)
_STATISTICS = ("mean", "std", "min", "max")
MARCH_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "lift_excursion",
    "lift_duration",
    "lifted_knee_peak",
    "other_knee_peak",
    "same_arm_corr",
    "opposite_arm_corr",
    "same_arm_range",
    "opposite_arm_range",
    "same_minus_opposite_range",
)
# Knee height and arm swing in torso lengths, so they mean the same for a small or a tall
# person. Adding these raised cross-validated accuracy over all 32 March videos from 92.6%
# to 93.5% (Knees Too Low 88.8% -> 91.7%), averaged over three ways of splitting the videos.
MARCH_BODY_FEATURE_NAMES: tuple[str, ...] = (
    "torso_knee_peak",
    "torso_knee_rise",
    "torso_other_knee_peak",
    "torso_same_wrist_range",
    "torso_opposite_wrist_range",
    "torso_wrist_range_difference",
    "torso_same_wrist_height_range",
    "torso_opposite_wrist_height_range",
    "lifted_knee_angle_min_deg",
    "lifted_hip_angle_min_deg",
)
MARCH_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{statistic}__{name}" for statistic in _STATISTICS for name in MARCH_BASE_FEATURE_NAMES)
    + MARCH_EXTRA_FEATURE_NAMES
    + MARCH_BODY_FEATURE_NAMES
)

_LEFT_KNEE = _INDEX["left_knee_height"]
_RIGHT_KNEE = _INDEX["right_knee_height"]
_LEFT_WRIST = _INDEX["left_wrist_travel"]
_RIGHT_WRIST = _INDEX["right_wrist_travel"]


@dataclass(frozen=True, slots=True)
class LiftConfig:
    """Thresholds for detecting one limb's repeated excursions in a 1-D signal."""

    enter: float = LIFT_ENTER  # rise over rest that starts a lift; below this is jitter
    exit_fraction: float = LIFT_EXIT_FRACTION
    rest_tolerance: float = REST_TOLERANCE
    min_seconds: float = LIFT_MIN_SECONDS
    max_seconds: float = LIFT_MAX_SECONDS
    baseline_seconds: float = BASELINE_SECONDS
    large_excursion: float = 0.30  # an opposite-side movement under this is ignored while this is active
    median_seconds: float = 0.15  # a landmark glitch of a frame or two never survives this
    analyzing_seconds: float = 0.15  # a rep this old counts as "in progress" (hides tiny blips)


# Knee height is in torso lengths. Since features measure left-right distances in the
# frame's height units (the portrait/landscape fix), the torso scale is smaller-shouldered
# and the old thresholds were rescaled by 0.55, the factor that best reproduces the
# per-video lift counts of the recordings (1,080 lifts vs 1,096 before).
MARCH_LIFT = LiftConfig(enter=0.055, rest_tolerance=0.022, large_excursion=0.165)


@dataclass(frozen=True, slots=True)
class LiftEvent:
    side: str  # "left" or "right"
    start_s: float
    peak_s: float
    end_s: float
    excursion: float
    peak_value: float


class LiftDetector:
    """Online detector for one leg's lifts from its knee-height signal.

    Knee height is ``(hip_y - knee_y)`` in torso units, so it rises when the knee
    rises. A lift is any rise of ``LIFT_ENTER`` over the resting height, however
    low the peak stays, which is what lets a "knees too low" march be judged
    instead of ignored.
    """

    def __init__(self, side: str, config: LiftConfig | None = None) -> None:
        self.side = side
        self._config = config or MARCH_LIFT
        self.reset()

    def reset(self) -> None:
        self._trough: float | None = None
        self._trough_s = 0.0
        self._rest_s = 0.0
        self._last_s = 0.0
        self._lifting = False
        self._start_s = 0.0
        self._peak = 0.0
        self._peak_s = 0.0

    def update(self, value: float, timestamp_s: float) -> LiftEvent | None:
        if not np.isfinite(value):
            return None
        if self._trough is None:
            self._trough, self._trough_s, self._last_s = value, timestamp_s, timestamp_s
            self._rest_s = timestamp_s
            return None
        dt = max(0.0, timestamp_s - self._last_s)
        self._last_s = timestamp_s

        config = self._config
        if not self._lifting:
            self._trough += (value - self._trough) * min(1.0, dt / config.baseline_seconds)
            if value < self._trough:
                self._trough, self._trough_s = value, timestamp_s
            if value <= self._trough + config.rest_tolerance:
                self._rest_s = timestamp_s  # the knee is still at rest
            if value - self._trough >= config.enter:
                self._lifting = True
                # A lift begins when the knee last rested, not when it was lowest:
                # a very steady signal would otherwise date it from long ago.
                self._start_s = self._rest_s
                self._peak, self._peak_s = value, timestamp_s
            return None

        if value > self._peak:
            self._peak, self._peak_s = value, timestamp_s
        excursion = self._peak - self._trough
        if timestamp_s - self._start_s > config.max_seconds:
            self._restart(value, timestamp_s)
            return None
        if value <= self._trough + config.exit_fraction * excursion:
            event = LiftEvent(self.side, self._start_s, self._peak_s, timestamp_s, excursion, self._peak)
            self._restart(value, timestamp_s)
            return event if timestamp_s - event.start_s >= config.min_seconds else None
        return None

    @property
    def current_excursion(self) -> float:
        return self._peak - self._trough if self._lifting and self._trough is not None else 0.0

    @property
    def lifting_seconds(self) -> float:
        """How long the current lift has been under way (0 when at rest)."""
        return max(0.0, self._last_s - self._start_s) if self._lifting else 0.0

    def _restart(self, value: float, timestamp_s: float) -> None:
        self._lifting = False
        self._trough, self._trough_s = value, timestamp_s
        self._rest_s = timestamp_s


class LiftTracker:
    """Both legs together, ignoring the standing leg's small bobbing.

    While one leg makes a large lift the supporting knee also shifts a little,
    which would otherwise be counted as a second, tiny lift. A small movement is
    dropped only when the opposite leg is in (or just finished) a large lift, so
    a genuinely "too low" march, where both legs make small lifts, still counts.
    """

    def __init__(self, config: LiftConfig | None = None) -> None:
        self._config = config or MARCH_LIFT
        self._detectors = {
            "left": LiftDetector("left", self._config),
            "right": LiftDetector("right", self._config),
        }
        self._recent: dict[str, deque[tuple[float, float]]] = {"left": deque(), "right": deque()}
        self._last_large_end = {"left": None, "right": None}

    def reset(self) -> None:
        for detector in self._detectors.values():
            detector.reset()
        for recent in self._recent.values():
            recent.clear()
        self._last_large_end = {"left": None, "right": None}

    @property
    def in_progress(self) -> bool:
        """True while a repetition is under way that will be judged when it ends.

        A small movement of one side is not counted while the opposite side is in a
        large one (see the class docstring), so it is not reported as in progress.
        """
        large = self._config.large_excursion
        for side, detector in self._detectors.items():
            if detector.lifting_seconds < self._config.analyzing_seconds:
                continue
            opposite = self._detectors["right" if side == "left" else "left"]
            if detector.current_excursion < large and opposite.current_excursion >= large:
                continue
            return True
        return False

    def _despiked(self, side: str, value: float, timestamp_s: float) -> float:
        recent = self._recent[side]
        recent.append((timestamp_s, value))
        while recent and recent[0][0] < timestamp_s - self._config.median_seconds:
            recent.popleft()
        return float(np.median([item[1] for item in recent]))

    def update(self, left_value: float, right_value: float, timestamp_s: float) -> list[LiftEvent]:
        events: list[LiftEvent] = []
        for side, value in (("left", left_value), ("right", right_value)):
            if not np.isfinite(value):
                continue
            event = self._detectors[side].update(self._despiked(side, float(value), timestamp_s), timestamp_s)
            if event is None:
                continue
            opposite = "right" if side == "left" else "left"
            last_large = self._last_large_end[opposite]
            large = self._config.large_excursion
            opposite_large = self._detectors[opposite].current_excursion >= large or (
                last_large is not None and last_large >= event.start_s
            )
            if event.excursion < large and opposite_large:
                continue
            if event.excursion >= large:
                self._last_large_end[side] = event.end_s
            events.append(event)
        return events


class MarchJudge:
    """Live judge: feed it frames, get one verdict per completed leg lift.

    Holds the recent frames, detects lifts with the same tracker used to build the
    training data, and classifies each finished lift window with ``classify``
    (``WorkoutPredictor.predict_window``). Nothing is reported while the user
    stands still, so the start position is never judged.
    """

    BUFFER_SECONDS = 6.0

    def __init__(
        self,
        classify: Callable[[Sequence[Sequence[float]], Sequence[float]], tuple[str, float]],
        config: LiftConfig | None = None,
    ) -> None:
        self._classify = classify
        self._tracker = LiftTracker(config)
        self._buffer: deque[tuple[float, Sequence[float]]] = deque()

    def reset(self) -> None:
        """Forget any half-seen lift (the user is repositioning or left the frame)."""
        self._tracker.reset()
        self._buffer.clear()

    @property
    def in_progress(self) -> bool:
        """A repetition is under way and will be judged when it finishes."""
        return self._tracker.in_progress

    def update(
        self, features: Sequence[float], left_knee: float, right_knee: float, timestamp_s: float
    ) -> list[tuple[str, float]]:
        self._buffer.append((timestamp_s, features))
        while self._buffer and self._buffer[0][0] < timestamp_s - self.BUFFER_SECONDS:
            self._buffer.popleft()
        verdicts: list[tuple[str, float]] = []
        for event in self._tracker.update(left_knee, right_knee, timestamp_s):
            times = np.asarray([item[0] for item in self._buffer], dtype=float)
            indexes = window_indexes(times, event)
            if not len(indexes):
                continue
            rows = [self._buffer[int(index)][1] for index in indexes]
            verdicts.append(self._classify(rows, times[indexes]))
        return verdicts


def segment_lifts(
    timestamps_s: Sequence[float],
    left_knee: Sequence[float],
    right_knee: Sequence[float],
    config: LiftConfig | None = None,
) -> list[LiftEvent]:
    """Offline segmentation; runs the exact online tracker over a recording."""
    tracker = LiftTracker(config)
    events: list[LiftEvent] = []
    for t, left, right in zip(timestamps_s, left_knee, right_knee):
        events.extend(tracker.update(float(left), float(right), float(t)))
    return sorted(events, key=lambda event: event.end_s)


def window_indexes(timestamps_s: Sequence[float], event: LiftEvent) -> np.ndarray:
    """Indexes of the ~10 Hz samples that make up a lift window (empty if too short)."""
    times = np.asarray(timestamps_s, dtype=float)
    start = event.start_s - PRE_ROLL_SECONDS
    grid = np.arange(start, event.end_s + 1e-9, 1.0 / SAMPLE_HZ)
    if times.size == 0 or grid.size == 0:
        return np.empty(0, dtype=int)
    indexes = np.unique(np.searchsorted(times, grid).clip(0, times.size - 1))
    indexes = indexes[(times[indexes] >= start - 0.1) & (times[indexes] <= event.end_s + 0.1)]
    return indexes if indexes.size >= MIN_WINDOW_SAMPLES else np.empty(0, dtype=int)


def _corr(first: np.ndarray, second: np.ndarray) -> float:
    if first.size < 3 or first.std() < 1e-6 or second.std() < 1e-6:
        return 0.0
    value = float(np.corrcoef(first, second)[0, 1])
    return value if np.isfinite(value) else 0.0


def window_vector(rows: Sequence[Sequence[float]], timestamps_s: Sequence[float]) -> np.ndarray:
    """Side-invariant feature vector for one lift window.

    Whichever leg lifted is treated as the "left" leg (the window is mirrored when
    the right leg lifted), so "arm on the same side as the lifted leg" is a single
    consistent feature rather than two mirrored ones.
    """
    matrix = np.asarray(rows, dtype=np.float32)
    times = np.asarray(timestamps_s, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES) or matrix.shape[0] < MIN_WINDOW_SAMPLES:
        raise ValueError(f"A march window needs at least {MIN_WINDOW_SAMPLES} rows of {len(FEATURE_NAMES)} features.")
    if matrix[:, _RIGHT_KNEE].max() > matrix[:, _LEFT_KNEE].max():
        matrix = mirror_features(matrix)

    lifted, other = matrix[:, _LEFT_KNEE], matrix[:, _RIGHT_KNEE]
    same_arm, opposite_arm = matrix[:, _LEFT_WRIST], matrix[:, _RIGHT_WRIST]
    selected = matrix[:, _BASE_INDEXES]
    statistics = np.concatenate(
        (selected.mean(axis=0), selected.std(axis=0), selected.min(axis=0), selected.max(axis=0))
    )
    same_range = float(np.ptp(same_arm))
    opposite_range = float(np.ptp(opposite_arm))
    extra = np.asarray(
        [
            float(lifted.max() - lifted.min()),
            float(times[-1] - times[0]),
            float(lifted.max()),
            float(other.max()),
            _corr(lifted, same_arm),
            _corr(lifted, opposite_arm),
            same_range,
            opposite_range,
            same_range - opposite_range,
        ],
        dtype=np.float32,
    )
    return np.concatenate((statistics, extra, _body_measures(matrix))).astype(np.float32)


def _body_measures(matrix: np.ndarray) -> np.ndarray:
    """MARCH_BODY_FEATURE_NAMES for a window already mirrored so the lifted leg is the left."""
    from .corrections import torso_length  # local import: corrections is a sibling module

    rows = matrix.astype(np.float64)
    torso = torso_length(rows)
    lifted = rows[:, _LEFT_KNEE] / torso
    other = rows[:, _RIGHT_KNEE] / torso
    same = rows[:, _LEFT_WRIST] / torso
    opposite = rows[:, _RIGHT_WRIST] / torso
    same_height = rows[:, _INDEX["landmark_15_y"]] / torso
    opposite_height = rows[:, _INDEX["landmark_16_y"]] / torso
    return np.asarray(
        [
            lifted.max(),
            lifted.max() - lifted.min(),
            other.max(),
            np.ptp(same),
            np.ptp(opposite),
            np.ptp(same) - np.ptp(opposite),
            np.ptp(same_height),
            np.ptp(opposite_height),
            rows[:, _INDEX["left_knee_angle"]].min() * 180.0,
            rows[:, _INDEX["left_hip_angle"]].min() * 180.0,
        ],
        dtype=np.float32,
    )
