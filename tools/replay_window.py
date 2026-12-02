"""Replay recorded videos through the live monitor's own judge wiring + the saved model.

Usage: python tools/replay_window.py "Static Lunges"
"""

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_synthetic_dataset import SOURCES, clean_real  # noqa: E402
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.march import MarchJudge  # noqa: E402
from workout_monitor.ml import WorkoutPredictor  # noqa: E402
from workout_monitor.monitor import _LIFT_CONFIGS, _WINDOW_SIGNALS  # noqa: E402

workout = sys.argv[1]
predictor = WorkoutPredictor(workout)
signals, config = _WINDOW_SIGNALS[workout], _LIFT_CONFIGS[workout]
data, _ = clean_real(workout, SOURCES[workout])
print(f"{workout}: replay of recorded videos (in-sample: the final model trained on them)")
print(f"{'true label':20s} {'video':7s} reps  verdicts")
totals = collections.defaultdict(lambda: [0, 0])
for (label, video), group in data.groupby(["label", "source_video"]):
    group = group.sort_values("timestamp_ms")
    times = group.timestamp_ms.to_numpy() / 1000
    rows = group[list(FEATURE_NAMES)].to_numpy(np.float32)
    judge = MarchJudge(predictor.predict_window, config)
    verdicts = []
    for i in range(len(group)):
        left, right = signals(rows[i])
        verdicts += judge.update(rows[i], left, right, times[i])
    counts = collections.Counter(name for name, _ in verdicts)
    totals[label][0] += counts.get(label, 0)
    totals[label][1] += len(verdicts)
    print(f"{label[:20]:20s} {video[-10:-4]:7s} {len(verdicts):3d}   {dict(counts)}")
for label, (right, total) in totals.items():
    print(f"   {label:20s} {right}/{total} = {right / max(total, 1):.0%}")

# Standing still: a real standing frame, small sensor noise, plus a landmark glitch about once a second.
standing = data.sort_values("timestamp_ms")[list(FEATURE_NAMES)].to_numpy(np.float32)
base = standing[int(np.argmax(standing[:, FEATURE_NAMES.index("left_knee_angle")] + standing[:, FEATURE_NAMES.index("right_knee_angle")]))]
rng = np.random.default_rng(0)
for noise in (0.005, 0.015):
    judge = MarchJudge(predictor.predict_window, config)
    verdicts = []
    for i in range(1800):
        row = base + rng.normal(0, noise, base.shape).astype(np.float32)
        if i % 30 == 7:
            row = base + rng.normal(0, 0.15, base.shape).astype(np.float32)  # a garbage frame
        left, right = signals(row)
        verdicts += judge.update(row, left, right, i / 30)
    print(f"Standing still 60 s (noise {noise}, glitch/s) -> {len(verdicts)} verdicts")
