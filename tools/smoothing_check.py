"""Does the live landmark smoothing shrink small knee lifts below the detection threshold?"""

import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workout_monitor.features import FEATURE_NAMES, LEFT_HIP, LEFT_KNEE, RIGHT_HIP, RIGHT_KNEE, PosePoint, normalize_landmarks  # noqa: E402
from workout_monitor.march import LiftTracker, MarchJudge  # noqa: E402
from workout_monitor.ml import WorkoutPredictor  # noqa: E402
from workout_monitor.pose import LandmarkSmoother  # noqa: E402
from workout_monitor.synthetic import is_synthetic  # noqa: E402

FPS = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
predictor = WorkoutPredictor("Standing March")
data = pd.read_csv(r"C:\claude\datasets\standing_march.csv")
data = data[~data.source_video.map(is_synthetic)]
landmark_columns = [f"landmark_{i}_{a}" for i in range(33) for a in ("x", "y", "z", "visibility")]
SCALE = 0.18  # a torso is roughly this fraction of the image, so stored torso-units -> image units

print(f"camera rate {FPS:g} fps\n{'true label':28s} {'video':7s} raw-lifts  smoothed-lifts  smoothed verdicts")
for (label, video), group in data.groupby(["label", "source_video"]):
    group = group.sort_values("timestamp_ms")
    stride = max(1, round(30.0 / FPS))
    group = group.iloc[::stride]
    times = group.timestamp_ms.to_numpy() / 1000.0
    rows = group[list(FEATURE_NAMES)].to_numpy(np.float32)
    raw = group[landmark_columns].to_numpy(np.float64).reshape(len(group), 33, 4)

    raw_tracker, smooth_tracker = LiftTracker(), LiftTracker()
    smoother = LandmarkSmoother()
    judge = MarchJudge(predictor.predict_window)
    raw_lifts, smooth_lifts, verdicts = 0, 0, []
    for i in range(len(group)):
        normalized_raw = raw[i]
        raw_lifts += len(raw_tracker.update(
            normalized_raw[LEFT_HIP, 1] - normalized_raw[LEFT_KNEE, 1],
            normalized_raw[RIGHT_HIP, 1] - normalized_raw[RIGHT_KNEE, 1], times[i]))
        image = [PosePoint(0.5 + p[0] * SCALE, 0.5 + p[1] * SCALE, p[2] * SCALE, p[3]) for p in raw[i]]
        smoothed = smoother.update(image, float(times[i]))
        norm = normalize_landmarks(smoothed)
        left, right = float(norm[LEFT_HIP, 1] - norm[LEFT_KNEE, 1]), float(norm[RIGHT_HIP, 1] - norm[RIGHT_KNEE, 1])
        smooth_lifts += len(smooth_tracker.update(left, right, times[i]))
        verdicts += judge.update(rows[i], left, right, times[i])
    print(f"{label[:28]:28s} {video[-10:-4]:7s} {raw_lifts:6d}    {smooth_lifts:8d}        {dict(collections.Counter(n for n, _ in verdicts))}")
