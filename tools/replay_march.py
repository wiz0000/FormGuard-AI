"""Replay recorded march videos (and a still pose) through the live MarchJudge + saved model."""

import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.march import MarchJudge  # noqa: E402
from workout_monitor.ml import WorkoutPredictor  # noqa: E402
from workout_monitor.synthetic import is_synthetic  # noqa: E402

predictor = WorkoutPredictor("Standing March")
data = pd.read_csv(r"C:\claude\datasets\standing_march.csv")
data = data[~data.source_video.map(is_synthetic)]
print(f"{'true label':42s} {'video':8s} lifts  verdicts (in-sample replay)")
for (label, video), group in data.groupby(["label", "source_video"]):
    group = group.sort_values("timestamp_ms")
    times = group.timestamp_ms.to_numpy() / 1000
    rows = group[list(FEATURE_NAMES)].to_numpy(np.float32)
    left, right = group.left_knee_height.to_numpy(), group.right_knee_height.to_numpy()
    judge = MarchJudge(predictor.predict_window)
    verdicts = []
    for i in range(len(group)):
        verdicts += judge.update(rows[i], left[i], right[i], times[i])
    counts = collections.Counter(name for name, _ in verdicts)
    print(f"{label[:42]:42s} {video[-10:-4]:8s} {len(verdicts):3d}    {dict(counts)}")

good = data[data.label == "Good"].sort_values("timestamp_ms")
base = good[list(FEATURE_NAMES)].to_numpy(np.float32)[5]
left_index, right_index = FEATURE_NAMES.index("left_knee_height"), FEATURE_NAMES.index("right_knee_height")
rng = np.random.default_rng(0)
judge = MarchJudge(predictor.predict_window)
verdicts = []
for i in range(600):
    row = base + rng.normal(0, 0.002, base.shape).astype(np.float32)
    verdicts += judge.update(
        row, float(base[left_index] + rng.normal(0, 0.01)), float(base[right_index] + rng.normal(0, 0.01)), i / 30
    )
print("\nStanding still for 20 s -> verdicts:", verdicts)
