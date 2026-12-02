"""Workout-specific repetition and hold counting state machines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .features import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    LEFT_WRIST,
    RIGHT_WRIST,
    PosePoint,
    angle_degrees,
)

# Squat start position: side-on to the camera, standing upright, hands clasped at the chest.
# Measured on the reference photo of that pose (shoulder gap 0.04, wrist gap 0.05, wrists 0.41
# torso lengths below the shoulders, 2 degrees of lean); a pose facing the camera has a shoulder
# gap of about 0.8. Gaps are in torso lengths.
SQUAT_MAX_SHOULDER_GAP = 0.35
SQUAT_MIN_KNEE_ANGLE = 155.0
SQUAT_MAX_WRIST_GAP = 0.40
SQUAT_WRIST_DROP_RANGE = (0.05, 0.85)

# Standing leg raises start position: facing the camera, upright, feet together, hands clasped at
# chest height. Reference photo: shoulder gap 0.67, ankle gap 0.43, wrist gap 0.32, wrists 0.60
# torso lengths below the shoulders, 2 degrees of lean; side-on, the shoulder gap is about 0.04.
LEG_RAISE_MIN_SHOULDER_GAP = 0.45
LEG_RAISE_MAX_ANKLE_GAP = 0.70
LEG_RAISE_MAX_WRIST_GAP = 0.60
LEG_RAISE_WRIST_DROP_RANGE = (0.15, 0.90)

# Standing march start position: facing the camera, upright, feet close together, arms hanging at
# the sides. Reference photo: shoulder gap 0.62, ankle gap 0.23, wrist gap 0.77, wrists 0.97 torso
# lengths below the shoulders (about hip height), 2 degrees of lean.
MARCH_MIN_SHOULDER_GAP = 0.45
MARCH_MAX_ANKLE_GAP = 0.70
MARCH_MIN_WRIST_DROP = 0.70
MARCH_MIN_WRIST_GAP = 0.45

# Standing side crunches start position: facing the camera, upright, feet close together, hands
# behind the head with the elbows out wide. Reference photo: shoulder gap 0.59, ankle gap 0.33,
# elbow gap 1.30, elbows 0.33 torso lengths above the shoulder line, 2 degrees of lean. The wrists
# are mostly hidden behind the head, so only the elbows are judged.
CRUNCH_MIN_SHOULDER_GAP = 0.45
CRUNCH_MAX_ANKLE_GAP = 0.70
CRUNCH_MIN_ELBOW_GAP = 0.90
CRUNCH_MAX_ELBOW_DROP = 0.15

# Static lunges start position: side-on to the camera, a split stance (one foot forward, one back),
# standing tall with the hands clasped at the chest. Reference photo: shoulder gap 0.03, ankle gap
# 0.85, wrist gap 0.10, wrists 0.56 torso lengths below the shoulders, both knees about 166 degrees,
# 14 degrees of forward lean. The forward lean is judged by the model ("Torso not Forward"), so only
# an extreme lean keeps the start from matching.
LUNGE_MAX_SHOULDER_GAP = 0.35
LUNGE_MIN_ANKLE_GAP = 0.50
LUNGE_MIN_KNEE_ANGLE = 150.0
LUNGE_MAX_TORSO_LEAN_DEGREES = 35.0
LUNGE_MAX_WRIST_GAP = 0.40
LUNGE_WRIST_DROP_RANGE = (0.05, 0.85)

# Seen from the side the far leg hides behind the near one, so these judge the clearer side only.
_SIDE_VIEW_WORKOUTS = frozenset({"Squat", "Static Lunges"})

START_MAX_TORSO_LEAN_DEGREES = 20.0
DEFAULT_FRAME_ASPECT = 16.0 / 9.0


@dataclass(frozen=True, slots=True)
class RepSnapshot:
    count: int
    phase: str
    metric: float
    hold_seconds: float = 0.0


class RepCounter:
    """Hysteresis-based counters that resist jitter around movement thresholds."""

    def __init__(self, workout: str) -> None:
        self.workout = workout
        self.count = 0
        self.phase = "ready"
        self._last_event_s = -10.0
        self._hold_started_s: float | None = None
        self._last_lift_side: str | None = None
        # Do not arm repetition counting while the user is still positioning
        # themselves in front of the camera.  The pose must be fully visible
        # and stable for a short period before any movement can count.
        self._armed = False
        self._stable_since_s: float | None = None
        self._last_stable_points: np.ndarray | None = None
        # Frame width / height; the squat start position compares horizontal and vertical distances.
        self.frame_aspect = DEFAULT_FRAME_ASPECT

    @property
    def armed(self) -> bool:
        """True once the user has held a stable, fully visible pose."""
        return self._armed

    @staticmethod
    def _xyz(landmarks: Sequence[PosePoint], index: int) -> np.ndarray:
        point = landmarks[index]
        return np.asarray([point.x, point.y, point.z], dtype=float)

    def _joint_angle(self, landmarks: Sequence[PosePoint], a: int, b: int, c: int) -> float:
        return angle_degrees(self._xyz(landmarks, a), self._xyz(landmarks, b), self._xyz(landmarks, c))

    def _debounced_increment(self, timestamp_s: float, minimum_interval: float = 0.35) -> None:
        if timestamp_s - self._last_event_s >= minimum_interval:
            self.count += 1
            self._last_event_s = timestamp_s

    def update(
        self,
        landmarks: Sequence[PosePoint] | None,
        timestamp_s: float,
        predicted_label: str | None = None,
    ) -> RepSnapshot:
        if not landmarks or len(landmarks) != 33:
            self._armed = False
            self._stable_since_s = None
            self._last_stable_points = None
            return RepSnapshot(self.count, self.phase, 0.0, self._hold_time(timestamp_s))

        # The tracking gate is only a startup gate. Once the user is positioned
        # and counting is armed, normal exercise movement must not disarm it.
        # Otherwise every squat/lunge would be mistaken for repositioning.
        if not self._armed:
            if not self._update_tracking_gate(landmarks, timestamp_s):
                return RepSnapshot(self.count, "ready", 0.0, self._hold_time(timestamp_s))

        method = {
            "Squat": self._squat,
            "Wall Sit": self._wall_sit,
            "Standing March": self._march,
            "Standing Side Crunches": self._side_crunch,
            "Standing Leg Raises": self._leg_raise,
            "Static Lunges": self._lunge,
        }.get(self.workout)
        if method is None:
            return RepSnapshot(self.count, self.phase, 0.0)
        return method(landmarks, timestamp_s, predicted_label)

    def _update_tracking_gate(
        self, landmarks: Sequence[PosePoint], timestamp_s: float
    ) -> bool:
        """Arm counting only after a fully visible, stable pose is established.

        This prevents walking into position, stepping back from the camera, or
        briefly producing distorted landmarks from being interpreted as the
        first repetition.
        """
        if self.workout in _SIDE_VIEW_WORKOUTS:
            # Side-on, the far leg hides behind the near one, so judge the clearer side only.
            required = max(
                (
                    (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                    (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
                ),
                key=lambda side: sum(float(landmarks[i].visibility) for i in side),
            )
        else:
            required = (
                LEFT_SHOULDER, RIGHT_SHOULDER,
                LEFT_HIP, RIGHT_HIP,
                LEFT_KNEE, RIGHT_KNEE,
                LEFT_ANKLE, RIGHT_ANKLE,
            )
        points = np.asarray(
            [[float(landmarks[i].x), float(landmarks[i].y)] for i in required],
            dtype=float,
        )
        visible = all(float(landmarks[i].visibility) >= 0.60 for i in required)
        in_frame = bool(np.all((points >= 0.02) & (points <= 0.98)))

        # The squat and the leg raises also need their start position before anything is
        # judged or counted.
        if not visible or not in_frame or start_pose_issues(self.workout, landmarks, self.frame_aspect):
            self._armed = False
            self._stable_since_s = None
            self._last_stable_points = None
            self.phase = "ready"
            return False

        if self._last_stable_points is None:
            movement = 0.0
        else:
            movement = float(np.mean(np.linalg.norm(points - self._last_stable_points, axis=1)))

        self._last_stable_points = points

        # MediaPipe coordinates are normalized to roughly 0..1.  A mean frame-to-
        # frame movement of 0.012 is small enough to represent a held position
        # while allowing normal landmark jitter.
        if movement > 0.012:
            self._stable_since_s = None
            self._armed = False
            self.phase = "ready"
            return False

        if self._stable_since_s is None:
            self._stable_since_s = timestamp_s

        if timestamp_s - self._stable_since_s < 0.75:
            self._armed = False
            self.phase = "ready"
            return False

        self._armed = True
        return True

    def _hold_time(self, timestamp_s: float) -> float:
        return max(0.0, timestamp_s - self._hold_started_s) if self._hold_started_s is not None else 0.0

    def _squat(self, lm: Sequence[PosePoint], ts: float, _: str | None) -> RepSnapshot:
        left = self._joint_angle(lm, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
        right = self._joint_angle(lm, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)
        metric = (left + right) / 2.0
        # Count shallow repetitions too; posture quality is decided by the model.
        # Hysteresis still prevents standing jitter from creating false reps.
        if metric < 145.0:
            self.phase = "lowered"
        elif metric > 154.0 and self.phase == "lowered":
            self._debounced_increment(ts)
            self.phase = "standing"
        elif metric > 154.0:
            self.phase = "standing"
        return RepSnapshot(self.count, self.phase, metric)

    def _lunge(self, lm: Sequence[PosePoint], ts: float, _: str | None) -> RepSnapshot:
        left = self._joint_angle(lm, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
        right = self._joint_angle(lm, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)
        metric = min(left, right)
        if metric < 112.0:
            self.phase = "lowered"
        elif metric > 153.0 and self.phase == "lowered":
            self._debounced_increment(ts, 0.5)
            self.phase = "standing"
        elif metric > 153.0:
            self.phase = "standing"
        return RepSnapshot(self.count, self.phase, metric)

    def _wall_sit(self, _: Sequence[PosePoint], ts: float, label: str | None) -> RepSnapshot:
        if label == "Good":
            if self._hold_started_s is None:
                self._hold_started_s = ts
            self.phase = "holding"
        else:
            held = self._hold_time(ts)
            if held >= 5.0:
                self._debounced_increment(ts, 1.0)
            self._hold_started_s = None
            self.phase = "reset"
        hold = self._hold_time(ts)
        return RepSnapshot(self.count, self.phase, hold, hold)

    def _march(self, lm: Sequence[PosePoint], ts: float, _: str | None) -> RepSnapshot:
        left_lift = lm[LEFT_HIP].y - lm[LEFT_KNEE].y
        right_lift = lm[RIGHT_HIP].y - lm[RIGHT_KNEE].y
        metric = max(left_lift, right_lift)
        side = "left" if left_lift > right_lift else "right"
        active = metric > 0.035
        if active and self.phase != "lifted" and side != self._last_lift_side:
            self._debounced_increment(ts, 0.25)
            self._last_lift_side = side
            self.phase = "lifted"
        elif not active:
            self.phase = "ready"
        return RepSnapshot(self.count, self.phase, metric)

    def _side_crunch(self, lm: Sequence[PosePoint], ts: float, _: str | None) -> RepSnapshot:
        shoulder_width = max(
            float(np.linalg.norm(self._xyz(lm, LEFT_SHOULDER) - self._xyz(lm, RIGHT_SHOULDER))),
            1e-5,
        )
        left = float(np.linalg.norm(self._xyz(lm, LEFT_ELBOW) - self._xyz(lm, LEFT_KNEE))) / shoulder_width
        right = float(np.linalg.norm(self._xyz(lm, RIGHT_ELBOW) - self._xyz(lm, RIGHT_KNEE))) / shoulder_width
        metric = min(left, right)
        if metric < 1.35:
            self.phase = "contracted"
        elif metric > 1.5 and self.phase == "contracted":
            self._debounced_increment(ts, 0.35)
            self.phase = "extended"
        elif metric > 1.5:
            self.phase = "extended"
        return RepSnapshot(self.count, self.phase, metric)

    def _leg_raise(self, lm: Sequence[PosePoint], ts: float, _: str | None) -> RepSnapshot:
        shoulder_width = max(
            float(np.linalg.norm(self._xyz(lm, LEFT_SHOULDER) - self._xyz(lm, RIGHT_SHOULDER))),
            1e-5,
        )
        left = abs(lm[LEFT_ANKLE].x - lm[LEFT_HIP].x) / shoulder_width
        right = abs(lm[RIGHT_ANKLE].x - lm[RIGHT_HIP].x) / shoulder_width
        metric = max(left, right)
        side = "left" if left > right else "right"
        if metric > 0.85:
            self.phase = f"{side}_raised"
        elif metric < 0.48 and self.phase.endswith("_raised"):
            self._debounced_increment(ts, 0.4)
            self.phase = "lowered"
        elif metric < 0.48:
            self.phase = "lowered"
        return RepSnapshot(self.count, self.phase, metric)


_CLASP_HANDS = "clasp your hands together at chest height"


def _torso_geometry(
    landmarks: Sequence[PosePoint], aspect: float
) -> tuple[Callable[[int], np.ndarray], np.ndarray, float, float]:
    """Image-space geometry shared by the start-position checks.

    Landmark x is a fraction of the frame width and y of its height, so x is scaled by
    ``aspect`` (width / height) to compare horizontal and vertical distances fairly.
    Returns a point lookup, the shoulder midpoint, the torso length and the torso's lean
    from vertical in degrees.
    """

    def image_xy(index: int) -> np.ndarray:
        return np.asarray([landmarks[index].x * aspect, landmarks[index].y], dtype=float)

    shoulders = (image_xy(LEFT_SHOULDER) + image_xy(RIGHT_SHOULDER)) / 2.0
    hips = (image_xy(LEFT_HIP) + image_xy(RIGHT_HIP)) / 2.0
    torso = max(float(np.linalg.norm(shoulders - hips)), 1e-6)
    lean = float(np.degrees(np.arctan2(abs(shoulders[0] - hips[0]), abs(shoulders[1] - hips[1]))))
    return image_xy, shoulders, torso, lean


def _hands_clasped(
    image_xy: Callable[[int], np.ndarray],
    shoulders: np.ndarray,
    torso: float,
    max_gap: float,
    drop_range: tuple[float, float],
) -> bool:
    """Wrists close together and between the shoulders and the hips (in torso lengths)."""
    gap = float(np.linalg.norm(image_xy(LEFT_WRIST) - image_xy(RIGHT_WRIST))) / torso
    drop = ((image_xy(LEFT_WRIST)[1] + image_xy(RIGHT_WRIST)[1]) / 2.0 - shoulders[1]) / torso
    low, high = drop_range
    return gap <= max_gap and low <= drop <= high


def _front_stance_issues(
    image_xy: Callable[[int], np.ndarray],
    torso: float,
    lean: float,
    min_shoulder_gap: float,
    max_ankle_gap: float,
) -> list[str]:
    """Facing the camera, upright, feet close together (the front-view workouts share this)."""
    issues: list[str] = []
    if abs(image_xy(LEFT_SHOULDER)[0] - image_xy(RIGHT_SHOULDER)[0]) / torso < min_shoulder_gap:
        issues.append("face the camera")
    if lean > START_MAX_TORSO_LEAN_DEGREES:
        issues.append("stand up straight")
    if abs(image_xy(LEFT_ANKLE)[0] - image_xy(RIGHT_ANKLE)[0]) / torso > max_ankle_gap:
        issues.append("bring your feet together")
    return issues


def _knee_angles(image_xy: Callable[[int], np.ndarray]) -> tuple[float, float]:
    """(left, right) knee angles in degrees, measured in the image plane.

    Side-on the legs lie flat in the image, so this is steadier than the 3D angle, whose depth
    estimate can make a straight leg read as bent.
    """
    left, right = (
        angle_degrees(image_xy(hip), image_xy(knee), image_xy(ankle))
        for hip, knee, ankle in ((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE))
    )
    return left, right


def squat_start_pose_issues(
    landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """Return what still differs from the squat start position; empty when it matches."""
    image_xy, shoulders, torso, lean = _torso_geometry(landmarks, aspect)
    issues: list[str] = []

    shoulder_gap = abs(image_xy(LEFT_SHOULDER)[0] - image_xy(RIGHT_SHOULDER)[0]) / torso
    if shoulder_gap > SQUAT_MAX_SHOULDER_GAP:
        issues.append("turn sideways to the camera")

    knee_angle = float(np.mean(_knee_angles(image_xy)))
    if knee_angle < SQUAT_MIN_KNEE_ANGLE or lean > START_MAX_TORSO_LEAN_DEGREES:
        issues.append("stand up straight")

    if not _hands_clasped(image_xy, shoulders, torso, SQUAT_MAX_WRIST_GAP, SQUAT_WRIST_DROP_RANGE):
        issues.append(_CLASP_HANDS)
    return issues


def leg_raise_start_pose_issues(
    landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """Return what still differs from the standing leg raise start position; empty when it matches."""
    image_xy, shoulders, torso, lean = _torso_geometry(landmarks, aspect)
    issues = _front_stance_issues(
        image_xy, torso, lean, LEG_RAISE_MIN_SHOULDER_GAP, LEG_RAISE_MAX_ANKLE_GAP
    )
    if not _hands_clasped(image_xy, shoulders, torso, LEG_RAISE_MAX_WRIST_GAP, LEG_RAISE_WRIST_DROP_RANGE):
        issues.append(_CLASP_HANDS)
    return issues


def march_start_pose_issues(
    landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """Return what still differs from the standing march start position; empty when it matches."""
    image_xy, shoulders, torso, lean = _torso_geometry(landmarks, aspect)
    issues = _front_stance_issues(image_xy, torso, lean, MARCH_MIN_SHOULDER_GAP, MARCH_MAX_ANKLE_GAP)

    wrist_gap = float(np.linalg.norm(image_xy(LEFT_WRIST) - image_xy(RIGHT_WRIST))) / torso
    wrist_drop = ((image_xy(LEFT_WRIST)[1] + image_xy(RIGHT_WRIST)[1]) / 2.0 - shoulders[1]) / torso
    if wrist_drop < MARCH_MIN_WRIST_DROP or wrist_gap < MARCH_MIN_WRIST_GAP:
        issues.append("let your arms hang down at your sides")
    return issues


def side_crunch_start_pose_issues(
    landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """Return what still differs from the standing side crunch start position; empty when it matches."""
    image_xy, shoulders, torso, lean = _torso_geometry(landmarks, aspect)
    issues = _front_stance_issues(image_xy, torso, lean, CRUNCH_MIN_SHOULDER_GAP, CRUNCH_MAX_ANKLE_GAP)

    elbow_gap = float(np.linalg.norm(image_xy(LEFT_ELBOW) - image_xy(RIGHT_ELBOW))) / torso
    elbow_drop = ((image_xy(LEFT_ELBOW)[1] + image_xy(RIGHT_ELBOW)[1]) / 2.0 - shoulders[1]) / torso
    if elbow_gap < CRUNCH_MIN_ELBOW_GAP or elbow_drop > CRUNCH_MAX_ELBOW_DROP:
        issues.append("put your hands behind your head, elbows out wide")
    return issues


def lunge_start_pose_issues(
    landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """Return what still differs from the static lunge start position; empty when it matches."""
    image_xy, shoulders, torso, lean = _torso_geometry(landmarks, aspect)
    issues: list[str] = []

    if abs(image_xy(LEFT_SHOULDER)[0] - image_xy(RIGHT_SHOULDER)[0]) / torso > LUNGE_MAX_SHOULDER_GAP:
        issues.append("turn sideways to the camera")
    if abs(image_xy(LEFT_ANKLE)[0] - image_xy(RIGHT_ANKLE)[0]) / torso < LUNGE_MIN_ANKLE_GAP:
        issues.append("step one foot forward and one back")
    if min(_knee_angles(image_xy)) < LUNGE_MIN_KNEE_ANGLE:
        issues.append("stand tall before you start")
    if lean > LUNGE_MAX_TORSO_LEAN_DEGREES:
        issues.append("stand up a little straighter")
    if not _hands_clasped(image_xy, shoulders, torso, LUNGE_MAX_WRIST_GAP, LUNGE_WRIST_DROP_RANGE):
        issues.append(_CLASP_HANDS)
    return issues


_START_POSE_CHECKS = {
    "Squat": squat_start_pose_issues,
    "Static Lunges": lunge_start_pose_issues,
    "Standing Leg Raises": leg_raise_start_pose_issues,
    "Standing March": march_start_pose_issues,
    "Standing Side Crunches": side_crunch_start_pose_issues,
}


def start_pose_issues(
    workout: str, landmarks: Sequence[PosePoint], aspect: float = DEFAULT_FRAME_ASPECT
) -> list[str]:
    """What still differs from the workout's start position; empty when it matches or it has none."""
    check = _START_POSE_CHECKS.get(workout)
    return check(landmarks, aspect) if check else []
