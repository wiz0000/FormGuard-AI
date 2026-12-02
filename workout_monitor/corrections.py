"""Measured posture corrections: how much to change a faulty rep so it becomes Good.

When the classifier labels a repetition as a fault, the same repetition is measured
(knee angle, hip height, knee lift, torso lean, ...) and compared with the typical
value of real Good repetitions in the training videos. The gap becomes the advice,
for example "Squat lower: bring your hips about 10 cm lower (bend your knees about
15° more)".

Units and honesty:
  * Angles come from MediaPipe's 3D world landmarks, so they do not depend on the
    camera's distance or frame shape. They are the most reliable numbers.
  * Distances are vertical distances measured in torso lengths and converted to
    centimetres with the user's height (torso ~ 30% of standing height). Left-right
    image distances are never used: training videos are portrait and the webcam is
    landscape, which stretches horizontal distances differently.
  * Every amount is rounded to the nearest 5 (cm or degrees). Below 5 it is "a little",
    and when the measurement does not clearly point toward Good, the advice is given
    without a number. A single webcam cannot support centimetre-exact claims.

The Good reference values are built by ``tools/build_corrections.py`` and saved as
``trained_models/<workout>_corrections.json``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .config import TRAINED_MODELS_DIR, slugify
from .features import FEATURE_NAMES

DEFAULT_USER_HEIGHT_CM = 160.0
TORSO_FRACTION_OF_HEIGHT = 0.30  # shoulder-to-hip landmark distance as a share of standing height
ROUND_TO = 5.0

_I = {name: index for index, name in enumerate(FEATURE_NAMES)}


def corrections_path(workout: str) -> Path:
    return TRAINED_MODELS_DIR / f"{slugify(workout)}_corrections.json"


# --------------------------------------------------------------------------- measurements


def _col(rows: np.ndarray, name: str) -> np.ndarray:
    return rows[:, _I[name]]


def lean_degrees(rows: np.ndarray) -> np.ndarray:
    """Torso lean from vertical per row, from the 3D (world) torso vector."""
    horizontal = np.sqrt(_col(rows, "torso_lean_x") ** 2 + _col(rows, "torso_lean_z") ** 2)
    return np.degrees(np.arcsin(np.clip(horizontal, 0.0, 1.0)))


def torso_length(rows: np.ndarray) -> np.ndarray:
    """Torso length per row in the rows' own vertical units (lean-corrected)."""
    shoulder_y = (_col(rows, "landmark_11_y") + _col(rows, "landmark_12_y")) / 2.0
    hip_y = (_col(rows, "landmark_23_y") + _col(rows, "landmark_24_y")) / 2.0
    cos_lean = np.clip(np.cos(np.radians(lean_degrees(rows))), 0.5, 1.0)
    return np.maximum(np.abs(hip_y - shoulder_y) / cos_lean, 1e-3)


def _in_torsos(rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    return values / torso_length(rows)


def _knee_angles(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _col(rows, "left_knee_angle") * 180.0, _col(rows, "right_knee_angle") * 180.0


def squat_hip_drop(rows: np.ndarray) -> float:
    """How far the hips sink relative to the knees at the bottom (torso lengths; + = hips lower)."""
    drop = (_col(rows, "left_knee_height") + _col(rows, "right_knee_height")) / 2.0
    return float(np.max(_in_torsos(rows, drop)))


def squat_knee_angle(rows: np.ndarray) -> float:
    left, right = _knee_angles(rows)
    return float(np.min((left + right) / 2.0))


def hold_hip_drop(rows: np.ndarray) -> float:
    """Wall-sit hip height relative to the knees during the hold (torso lengths; + = hips lower)."""
    drop = (_col(rows, "left_knee_height") + _col(rows, "right_knee_height")) / 2.0
    return float(np.median(_in_torsos(rows, drop)))


def hold_knee_angle(rows: np.ndarray) -> float:
    left, right = _knee_angles(rows)
    return float(np.median((left + right) / 2.0))


def mean_lean(rows: np.ndarray) -> float:
    return float(np.mean(lean_degrees(rows)))


def peak_lean(rows: np.ndarray) -> float:
    return float(np.max(lean_degrees(rows)))


def knee_lift(rows: np.ndarray) -> float:
    """Highest the lifted knee gets relative to the hip (torso lengths; 0 = hip height)."""
    lift = np.maximum(_col(rows, "left_knee_height"), _col(rows, "right_knee_height"))
    return float(np.max(_in_torsos(rows, lift)))


def elbow_gap(rows: np.ndarray) -> float:
    """Closest vertical gap between an elbow and the same-side knee (torso lengths; + = elbow above)."""
    left = _col(rows, "landmark_25_y") - _col(rows, "landmark_13_y")
    right = _col(rows, "landmark_26_y") - _col(rows, "landmark_14_y")
    return float(np.min(_in_torsos(rows, np.minimum(left, right))))


def leg_opening(rows: np.ndarray) -> float:
    """How far the raised leg opens out from the body line (degrees, from the 3D landmarks)."""
    side = np.minimum(_col(rows, "left_body_side_angle"), _col(rows, "right_body_side_angle")) * 180.0
    return float(np.max(180.0 - side))


def front_knee_angle(rows: np.ndarray) -> float:
    left, right = _knee_angles(rows)
    return float(np.min(np.minimum(left, right)))


MEASURES: dict[str, tuple[Callable[[np.ndarray], float], str]] = {
    "squat_hip_drop": (squat_hip_drop, "torso"),
    "squat_knee_angle": (squat_knee_angle, "deg"),
    "hold_hip_drop": (hold_hip_drop, "torso"),
    "hold_knee_angle": (hold_knee_angle, "deg"),
    "mean_lean": (mean_lean, "deg"),
    "peak_lean": (peak_lean, "deg"),
    "knee_lift": (knee_lift, "torso"),
    "elbow_gap": (elbow_gap, "torso"),
    "leg_opening": (leg_opening, "deg"),
    "front_knee_angle": (front_knee_angle, "deg"),
}


# --------------------------------------------------------------------------- advice


@dataclass(frozen=True, slots=True)
class Part:
    measure: str
    direction: int  # +1: the measurement must increase to reach Good, -1: decrease
    text: str  # "{amount}" is replaced by e.g. "10 cm" or "15°"


@dataclass(frozen=True, slots=True)
class Correction:
    fallback: str  # advice without a number
    primary: Part | None = None
    secondary: Part | None = None  # shown in brackets after the primary


CORRECTIONS: dict[str, dict[str, Correction]] = {
    "Squat": {
        "Too High": Correction(
            "Squat lower: bend your knees more until your thighs are about level.",
            Part("squat_hip_drop", +1, "Squat lower: bring your hips about {amount} lower"),
            Part("squat_knee_angle", -1, "bend your knees about {amount} more"),
        ),
        "Too Low": Correction(
            "Don't squat so deep: stop when your thighs are about level.",
            Part("squat_hip_drop", -1, "Don't squat so deep: stop about {amount} higher"),
            Part("squat_knee_angle", +1, "about {amount} less knee bend"),
        ),
        "Leaned Forward": Correction(
            "Keep your chest up and your back straighter.",
            Part("mean_lean", -1, "Keep your chest up: lean about {amount} less"),
        ),
    },
    "Wall Sit": {
        "Hips Too High": Correction(
            "Slide down the wall until your thighs are level with your knees.",
            Part("hold_hip_drop", +1, "Slide down the wall about {amount}"),
            Part("hold_knee_angle", -1, "bend your knees about {amount} more"),
        ),
        "Hips Too Low": Correction(
            "Push up the wall until your thighs are level with your knees.",
            Part("hold_hip_drop", -1, "Push up the wall about {amount}"),
            Part("hold_knee_angle", +1, "bend your knees about {amount} less"),
        ),
        "Back Too Far": Correction(
            "Rest your back flat against the wall.",
            Part("mean_lean", -1, "Rest your back flat against the wall: lean about {amount} less"),
        ),
    },
    "Standing March": {
        "Knees Too Low": Correction(
            "Lift your knee higher, up to hip height.",
            Part("knee_lift", +1, "Lift your knee about {amount} higher, up to hip height"),
        ),
        "Arms Not Moving": Correction("Swing your arms as you march: the arm opposite the lifted knee goes forward."),
        "Arms Moving on the Same Side as the Leg": Correction(
            "Swing the arm opposite the lifted knee, not the arm on the same side."
        ),
    },
    "Standing Side Crunches": {
        "Knees Too Low": Correction(
            "Lift your knee higher toward your elbow.",
            Part("knee_lift", +1, "Lift your knee about {amount} higher toward your elbow"),
        ),
        "Elbow Too Far": Correction(
            "Bring your elbow down to meet your knee.",
            Part("elbow_gap", -1, "Bring your elbow about {amount} lower, down to your knee"),
        ),
    },
    "Standing Leg Raises": {
        "Too Low": Correction(
            "Raise your leg higher out to the side.",
            Part("leg_opening", +1, "Raise your leg about {amount} higher out to the side"),
        ),
        "Excessive Torso Lean": Correction(
            "Keep your upper body upright while the leg rises.",
            Part("peak_lean", -1, "Keep your upper body upright: lean about {amount} less"),
        ),
    },
    "Static Lunges": {
        "Too high": Correction(
            "Bend your front knee more and lower your hips.",
            Part("front_knee_angle", -1, "Bend your front knee about {amount} more and lower your hips"),
        ),
        "Torso not Forward": Correction(
            "Lean your upper body slightly forward.",
            Part("mean_lean", +1, "Lean your upper body forward about {amount} more"),
        ),
    },
}


def _rounded(value: float) -> float:
    return ROUND_TO * round(value / ROUND_TO)


def _amount(part: Part, needed: float, unit: str, torso_cm: float) -> str | None:
    """The change to ask for, or None when the measurement does not point toward Good."""
    if needed * part.direction <= 0:
        return None
    size = abs(needed) * (torso_cm if unit == "torso" else 1.0)
    rounded = _rounded(size)
    if rounded < ROUND_TO:
        return None
    return f"{rounded:.0f} cm" if unit == "torso" else f"{rounded:.0f}°"


class CorrectionAdvisor:
    """Turns a faulty repetition into measured advice, using the saved Good reference."""

    def __init__(self, workout: str, user_height_cm: float = DEFAULT_USER_HEIGHT_CM,
                 reference: dict | None = None) -> None:
        self.workout = workout
        self.torso_cm = max(80.0, min(230.0, float(user_height_cm))) * TORSO_FRACTION_OF_HEIGHT
        if reference is None:
            path = corrections_path(workout)
            reference = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self._good = {name: stats["Good"]["median"]
                      for name, stats in reference.get("measures", {}).items() if "Good" in stats}

    def advise(self, label: str, rows: Sequence[Sequence[float]]) -> str | None:
        """Advice for one faulty rep (None for Good, or a label without a correction)."""
        correction = CORRECTIONS.get(self.workout, {}).get(label)
        if correction is None:
            return None
        matrix = np.asarray(rows, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != len(FEATURE_NAMES):
            return correction.fallback
        primary = self._part(correction.primary, matrix)
        if primary is None:
            return correction.fallback
        secondary = self._part(correction.secondary, matrix)
        return f"{primary} ({secondary})." if secondary else f"{primary}."

    def _part(self, part: Part | None, rows: np.ndarray) -> str | None:
        if part is None or part.measure not in self._good:
            return None
        function, unit = MEASURES[part.measure]
        value = function(rows)
        if not math.isfinite(value):
            return None
        amount = _amount(part, self._good[part.measure] - value, unit, self.torso_cm)
        return part.text.format(amount=amount) if amount else None


def spoken(text: str) -> str:
    """The advice as a speech engine should read it."""
    return text.replace("°", " degrees").replace(" cm", " centimeters")
