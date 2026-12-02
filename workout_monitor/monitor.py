"""Background webcam and recorded-video processing sessions."""

from __future__ import annotations

import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import POSE_MODEL_PATH
from .corrections import DEFAULT_USER_HEIGHT_CM, CorrectionAdvisor
from .dataset import DatasetWriter, LabeledFrame
from .crunch import CRUNCH_LIFT, closeness
from .features import FEATURE_NAMES, extract_feature_vector
from .leg_raise import LEG_RAISE_LIFT, lateral
from .lunge import LUNGE_LIFT, depth
from .march import MARCH_LIFT, MarchJudge
from .ml import WINDOW_WORKOUTS, ModelRepository, WorkoutPredictor
from .pose import LandmarkSmoother, PoseDetector, draw_pose
from .repetition import RepCounter, RepSnapshot, start_pose_issues

_LEFT_KNEE_HEIGHT = FEATURE_NAMES.index("left_knee_height")
_RIGHT_KNEE_HEIGHT = FEATURE_NAMES.index("right_knee_height")

# Per window-judged workout: the (left, right) signals whose excursions mark one
# repetition, the detector thresholds, and the idle prompt shown before the first rep.
_WINDOW_SIGNALS = {
    "Standing March": lambda f: (float(f[_LEFT_KNEE_HEIGHT]), float(f[_RIGHT_KNEE_HEIGHT])),
    "Standing Side Crunches": closeness,
    "Static Lunges": depth,
    "Standing Leg Raises": lateral,
}
_LIFT_CONFIGS = {
    "Standing March": MARCH_LIFT,
    "Standing Side Crunches": CRUNCH_LIFT,
    "Static Lunges": LUNGE_LIFT,
    "Standing Leg Raises": LEG_RAISE_LIFT,
}
_VERDICT_HOLD_SECONDS = 0.7  # how long a verdict stays up before "Analyzing" may replace it
_HOLD_ADVICE_FRAMES = 15  # Wall Sit: recent frames measured for a correction (~0.5 s)
_HOLD_ADVICE_SECONDS = 1.0  # Wall Sit: how often the measured correction is refreshed


def _is_analyzing(rep_in_progress: bool, elapsed_s: float, verdict_until_s: float) -> bool:
    """Show "Analyzing" while a rep is under way, but never over a fresh verdict."""
    return rep_in_progress and elapsed_s >= verdict_until_s


_ANALYZING_MESSAGES = {
    "Standing March": "Finish the step to receive your form result.",
    "Standing Side Crunches": "Finish the crunch to receive your form result.",
    "Static Lunges": "Finish the lunge to receive your form result.",
    "Standing Leg Raises": "Finish the raise to receive your form result.",
}
# Workouts that wait for a start position (see repetition.start_pose_issues) before judging.
_START_MESSAGES = {
    "Squat": "Stand sideways, upright, with your hands clasped at chest height.",
    "Standing Leg Raises": "Face the camera, feet together, with your hands clasped at chest height.",
    "Standing March": "Face the camera, standing upright with your arms hanging at your sides.",
    "Standing Side Crunches": "Face the camera, feet together, with your hands behind your head and elbows out wide.",
    "Static Lunges": "Stand sideways in a split stance, one foot forward and one back, hands clasped at chest height.",
}
_READY_MESSAGES = {
    "Standing March": "Start marching when ready.",
    "Standing Side Crunches": "Start your side crunches when ready.",
    "Static Lunges": "Start your lunges when ready.",
    "Standing Leg Raises": "Start your leg raises when ready.",
}


@dataclass(slots=True)
class MonitorFrame:
    frame_bgr: Any
    posture: str
    confidence: float
    repetitions: int
    hold_seconds: float
    elapsed_seconds: float
    pose_found: bool
    message: str = ""
    calibration_status: str = "waiting"
    calibration_score: int = 0
    calibration_message: str = "Position yourself so your full body is visible."


@dataclass(slots=True)
class SessionSummary:
    workout: str
    duration_seconds: float
    repetitions: int
    average_confidence: float
    posture_counts: dict[str, int]


@dataclass(slots=True)
class LabelerFrame:
    frame_bgr: Any
    frame_index: int
    timestamp_ms: int
    duration_ms: int
    pose_found: bool
    recording: bool
    recorded_pose_frames: int
    ended: bool = False


def _put_latest(target: queue.Queue[Any], item: Any) -> None:
    try:
        target.put_nowait(item)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(item)


class MonitoringSession:
    def __init__(
        self, workout: str, camera_index: int = 0, user_height_cm: float = DEFAULT_USER_HEIGHT_CM
    ) -> None:
        self.workout = workout
        self.camera_index = camera_index
        self.user_height_cm = user_height_cm  # turns measured corrections into centimetres
        self.frames: queue.Queue[MonitorFrame] = queue.Queue(maxsize=2)
        self.errors: queue.Queue[str] = queue.Queue()
        self.finished: queue.Queue[SessionSummary] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="workout-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        capture = None
        detector = None
        started = time.monotonic()
        confidences: list[float] = []
        postures: Counter[str] = Counter()
        counter = RepCounter(self.workout)
        smoother = LandmarkSmoother()
        squat_active = False
        squat_window: list[tuple[list[float], float, float]] = []
        last_squat_posture = "Ready"
        last_squat_confidence = 0.0
        window_judge: MarchJudge | None = None
        window_count = 0
        verdict_until = 0.0
        # Measured correction for the latest faulty verdict ("Squat lower: ... about 10 cm ...").
        advisor = CorrectionAdvisor(self.workout, self.user_height_cm)
        last_advice: str | None = None
        judged_rows: list = []  # the rows of each window the judge classified, in order
        hold_rows: deque = deque(maxlen=_HOLD_ADVICE_FRAMES)
        advice_at = -_HOLD_ADVICE_SECONDS
        try:
            import cv2

            if not ModelRepository().model_exists(self.workout):
                raise RuntimeError(
                    f"Train a {self.workout} model before starting live monitoring."
                )
            predictor = WorkoutPredictor(self.workout)
            if self.workout in WINDOW_WORKOUTS:
                if predictor.feature_strategy != WINDOW_WORKOUTS[self.workout][0]:
                    raise RuntimeError(
                        f"The saved {self.workout} model judges single frames. Retrain it so it "
                        f'judges each repetition (run: python tools/train_windows.py "{self.workout}").'
                    )
                def classify_window(rows, timestamps_s):
                    judged_rows.append(rows)  # kept so the verdict's rep can be measured
                    return predictor.predict_window(rows, timestamps_s)

                window_judge = MarchJudge(classify_window, _LIFT_CONFIGS[self.workout])
            detector = PoseDetector(POSE_MODEL_PATH)
            backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
            capture = cv2.VideoCapture(self.camera_index, backend)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                raise RuntimeError(
                    "The webcam could not be opened. Check camera permissions and close other camera apps."
                )

            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("The webcam stopped returning frames.")
                elapsed = time.monotonic() - started
                counter.frame_aspect = frame.shape[1] / max(frame.shape[0], 1)
                pose = detector.detect(frame, int(elapsed * 1000))
                posture = "No pose detected"
                confidence = 0.0
                features = None
                if pose.found:
                    # Model features stay on raw landmarks to match the training data; the
                    # frame's shape is passed so a landscape webcam matches portrait videos.
                    features = extract_feature_vector(
                        pose.landmarks or (), pose.world_landmarks, aspect=counter.frame_aspect
                    )
                # Counting and the overlay use temporally filtered landmarks so
                # single-frame glitches cannot register as movement.
                landmarks = smoother.update(pose.landmarks, elapsed)

                if self.workout == "Squat":
                    snapshot = counter.update(landmarks, elapsed, None)
                    if not counter.armed:
                        # Not in the start position yet (or repositioning): nothing is judged.
                        squat_active = False
                        squat_window = []
                    is_active = bool(pose.found and counter.armed and snapshot.metric < 150.0)
                    is_standing = bool(pose.found and counter.armed and snapshot.metric > 154.0)
                    if is_active and features is not None:
                        if not squat_active:
                            squat_window = []
                        squat_window.append((list(features), snapshot.metric, elapsed))
                        squat_active = True
                        posture = "Analyzing"
                    elif is_standing and squat_active:
                        if len(squat_window) >= 3:
                            bottom_index = min(
                                range(len(squat_window)), key=lambda index: squat_window[index][1]
                            )
                            bottom_time = squat_window[bottom_index][2]
                            # Match the generated dataset's seven 10 Hz samples
                            # centered on the lowest point, regardless of webcam FPS.
                            selected_indexes = sorted(
                                {
                                    min(
                                        range(len(squat_window)),
                                        key=lambda index: abs(
                                            squat_window[index][2] - (bottom_time + offset)
                                        ),
                                    )
                                    for offset in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
                                }
                            )
                            bottom_features = [squat_window[index][0] for index in selected_indexes]
                            last_squat_posture, last_squat_confidence = predictor.predict_repetition(
                                bottom_features
                            )
                            last_advice = advisor.advise(last_squat_posture, bottom_features)
                            confidences.append(last_squat_confidence)
                            postures[last_squat_posture] += 1
                        squat_window = []
                        squat_active = False
                        posture = last_squat_posture
                        confidence = last_squat_confidence
                    elif pose.found:
                        posture = last_squat_posture
                        confidence = last_squat_confidence
                elif self.workout in WINDOW_WORKOUTS:
                    snapshot = counter.update(landmarks, elapsed, None)
                    if counter.armed and pose.found and features is not None:
                        # Repetitions are detected on the RAW frame features, like the
                        # training data. Smoothing flattens small movements (a too-low
                        # knee, a short crunch) below the detection threshold so they
                        # would never be judged.
                        left_signal, right_signal = _WINDOW_SIGNALS[self.workout](features)
                        judged_rows.clear()
                        verdicts = window_judge.update(features, left_signal, right_signal, elapsed)
                        for (label, label_confidence), rep_rows in zip(verdicts, judged_rows):
                            last_squat_posture, last_squat_confidence = label, label_confidence
                            last_advice = advisor.advise(label, rep_rows)
                            verdict_until = elapsed + _VERDICT_HOLD_SECONDS
                            window_count += 1
                            confidences.append(label_confidence)
                            postures[label] += 1
                    elif not counter.armed:
                        window_judge.reset()  # repositioning: don't judge a half-seen rep
                    if pose.found:
                        # Like the squat: "Analyzing" while a rep is under way, then its
                        # verdict. Each verdict is held briefly so that a back-to-back
                        # rep (the other leg or side starting) cannot bury it.
                        if _is_analyzing(window_judge.in_progress, elapsed, verdict_until):
                            posture = "Analyzing"
                        else:
                            posture = last_squat_posture
                            confidence = last_squat_confidence
                    snapshot = RepSnapshot(window_count, snapshot.phase, snapshot.metric, snapshot.hold_seconds)
                else:
                    if pose.found and features is not None:
                        posture, confidence = predictor.predict(features)
                        confidences.append(confidence)
                        postures[posture] += 1
                        hold_rows.append(features)
                        if posture == "Good":
                            last_advice = None
                        elif elapsed - advice_at >= _HOLD_ADVICE_SECONDS:
                            # Refreshed once a second so the number does not flicker.
                            last_advice = advisor.advise(posture, list(hold_rows))
                            advice_at = elapsed
                    snapshot = counter.update(landmarks, elapsed, posture if pose.found else None)
                calibration_status, calibration_score, calibration_message = _camera_calibration(landmarks)
                awaiting_start = self.workout in _START_MESSAGES and pose.found and not counter.armed
                if awaiting_start and calibration_status != "waiting":
                    issues = start_pose_issues(self.workout, landmarks, counter.frame_aspect)
                    calibration_status = "adjust"
                    calibration_score = min(calibration_score, 80)
                    calibration_message = (
                        "Start position: " + "; ".join(issues) + "."
                        if issues
                        else "Start position matched - hold still."
                    )
                draw_pose(frame, landmarks)
                if posture == "Good":
                    message = "Great form - keep going."
                elif posture == "No pose detected":
                    message = "Step back until your full body is visible."
                elif posture == "Ready":
                    message = (
                        _START_MESSAGES[self.workout]
                        if awaiting_start
                        else _READY_MESSAGES.get(self.workout, "Begin the next squat when ready.")
                    )
                elif posture == "Analyzing":
                    message = _ANALYZING_MESSAGES.get(self.workout, "Finish the squat to receive your form result.")
                else:
                    message = last_advice or f"Adjust your form: {posture}."
                _put_latest(
                    self.frames,
                    MonitorFrame(
                        frame_bgr=frame,
                        posture=posture,
                        confidence=confidence,
                        repetitions=snapshot.count,
                        hold_seconds=snapshot.hold_seconds,
                        elapsed_seconds=elapsed,
                        pose_found=pose.found,
                        message=message,
                        calibration_status=calibration_status,
                        calibration_score=calibration_score,
                        calibration_message=calibration_message,
                    ),
                )
        except Exception as exc:
            self.errors.put(str(exc))
        finally:
            if capture is not None:
                capture.release()
            if detector is not None:
                detector.close()
            duration = time.monotonic() - started
            summary = SessionSummary(
                workout=self.workout,
                duration_seconds=duration,
                repetitions=window_count if self.workout in WINDOW_WORKOUTS else counter.count,
                average_confidence=float(np.mean(confidences)) if confidences else 0.0,
                posture_counts=dict(postures),
            )
            try:
                self.finished.put_nowait(summary)
            except queue.Full:
                pass


def _camera_calibration(landmarks: Any) -> tuple[str, int, str]:
    """Estimate camera framing quality from the raw image-space pose landmarks.

    The training CSV contains normalized/body-centered landmarks, so it cannot
    recover a physical camera height in centimeters. This gate instead checks
    the framing conditions that the live pose detector can actually observe:
    full-body coverage, centering, and landmark visibility.
    """
    if not landmarks or len(landmarks) != 33:
        return "waiting", 0, "Step back until your full body is visible."

    required = (0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
    visible_values = [float(landmarks[i].visibility) for i in required]
    mean_visibility = float(np.mean(visible_values))
    lower_visibility = float(np.mean([float(landmarks[i].visibility) for i in (23, 24, 25, 26, 27, 28, 29, 30)]))

    x_values = [float(landmarks[i].x) for i in required]
    y_values = [float(landmarks[i].y) for i in required]
    left = min(x_values)
    right = max(x_values)
    top = min(y_values)
    bottom = max(y_values)
    center_x = (left + right) / 2.0
    body_height = bottom - top

    score = 100
    issues: list[str] = []

    if top > 0.10:
        score -= 15
        issues.append("move slightly closer or lower the camera")
    if bottom < 0.90:
        score -= 20
        issues.append("move slightly farther back")
    if left < 0.03 or right > 0.97:
        score -= 15
        issues.append("center your body in the frame")
    if center_x < 0.40 or center_x > 0.60:
        score -= 10
        issues.append("center yourself")
    if body_height < 0.70:
        score -= 10
        issues.append("move closer")
    if mean_visibility < 0.75:
        score -= 15
        issues.append("improve lighting / visibility")
    if lower_visibility < 0.72:
        score -= 15
        issues.append("make both legs and feet clearly visible")

    score = max(0, min(100, score))
    if score >= 85:
        return "good", score, "Camera setup looks good. Full-body framing is ready."
    if score >= 65:
        return "adjust", score, "Adjust: " + "; ".join(dict.fromkeys(issues)) + "."
    return "poor", score, "Camera setup needs adjustment: " + "; ".join(dict.fromkeys(issues)) + "."


class VideoLabelerSession:
    """Plays a recorded video and captures feature rows between manual rep boundaries."""

    def __init__(self, video_path: str | Path, workout: str, dataset_path: str | Path) -> None:
        self.video_path = Path(video_path)
        self.workout = workout
        self.dataset_path = Path(dataset_path)
        self.frames: queue.Queue[LabelerFrame] = queue.Queue(maxsize=2)
        self.errors: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._recording = False
        self._recorded: list[LabeledFrame] = []
        self._lock = threading.Lock()
        self._seek_delta_seconds = 0.0
        self._thread: threading.Thread | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="video-labeler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def toggle_pause(self) -> bool:
        if self._pause.is_set():
            self._pause.clear()
            return False
        self._pause.set()
        return True

    def seek(self, delta_seconds: float) -> None:
        with self._lock:
            self._seek_delta_seconds += float(delta_seconds)

    def begin_repetition(self) -> None:
        with self._lock:
            if self._recording:
                raise RuntimeError("A repetition is already being recorded.")
            self._recorded = []
            self._recording = True

    def cancel_repetition(self) -> None:
        with self._lock:
            self._recorded = []
            self._recording = False

    def save_repetition(self, label: str) -> tuple[str, int]:
        with self._lock:
            if not self._recording:
                raise RuntimeError("Select 'Mark rep start' before saving a repetition.")
            frames = list(self._recorded)
            self._recorded = []
            self._recording = False
        rep_id, count = DatasetWriter(self.dataset_path).append_repetition(
            self.workout, label, self.video_path.name, frames
        )
        return rep_id, count

    def _run(self) -> None:
        capture = None
        detector = None
        try:
            import cv2

            if not self.video_path.is_file():
                raise RuntimeError(f"Video not found: {self.video_path}")
            capture = cv2.VideoCapture(str(self.video_path))
            if not capture.isOpened():
                raise RuntimeError("The selected video could not be decoded by OpenCV.")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            fps = fps if np.isfinite(fps) and fps > 1.0 else 30.0
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_ms = int((frame_count / fps) * 1000) if frame_count > 0 else 0
            detector = PoseDetector(POSE_MODEL_PATH)

            while not self._stop.is_set():
                if self._pause.is_set():
                    time.sleep(0.04)
                    continue
                with self._lock:
                    seek_delta = self._seek_delta_seconds
                    self._seek_delta_seconds = 0.0
                if seek_delta:
                    current_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, current_ms + seek_delta * 1000.0))
                    detector.close()
                    detector = PoseDetector(POSE_MODEL_PATH)

                tick = time.monotonic()
                ok, frame = capture.read()
                if not ok:
                    _put_latest(
                        self.frames,
                        LabelerFrame(None, frame_count, duration_ms, duration_ms, False, False, 0, True),
                    )
                    break
                frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
                pose = detector.detect(frame, timestamp_ms)
                draw_pose(frame, pose.landmarks)
                if pose.found:
                    features = extract_feature_vector(
                        pose.landmarks or (), pose.world_landmarks,
                        aspect=frame.shape[1] / max(frame.shape[0], 1),
                    )
                    with self._lock:
                        if self._recording:
                            self._recorded.append(LabeledFrame(frame_index, timestamp_ms, features))
                with self._lock:
                    recording = self._recording
                    recorded_count = len(self._recorded)
                _put_latest(
                    self.frames,
                    LabelerFrame(
                        frame, frame_index, timestamp_ms, duration_ms, pose.found, recording, recorded_count
                    ),
                )
                delay = max(0.0, (1.0 / fps) - (time.monotonic() - tick))
                if delay:
                    time.sleep(delay)
        except Exception as exc:
            self.errors.put(str(exc))
        finally:
            if capture is not None:
                capture.release()
            if detector is not None:
                detector.close()
