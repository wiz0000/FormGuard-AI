"""What the user sees on screen while recorded videos play: 'Analyzing' during a rep, then the verdict.

Usage: python tools/replay_display.py "Standing March"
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
from workout_monitor.monitor import _LIFT_CONFIGS, _VERDICT_HOLD_SECONDS, _WINDOW_SIGNALS, _is_analyzing  # noqa: E402

workout = sys.argv[1]
predictor = WorkoutPredictor(workout)
signals, config = _WINDOW_SIGNALS[workout], _LIFT_CONFIGS[workout]
data, _ = clean_real(workout, SOURCES[workout])

shown_verdicts = 0
total_verdicts = 0
analyzing_frames = 0
frames = 0
longest_verdict_gap = []
for (label, video), group in data.groupby(["label", "source_video"]):
    group = group.sort_values("timestamp_ms")
    times = group.timestamp_ms.to_numpy() / 1000
    rows = group[list(FEATURE_NAMES)].to_numpy(np.float32)
    judge = MarchJudge(predictor.predict_window, config)
    last, verdict_until = "Ready", 0.0
    prev_display = None
    visible_run = {}
    for i in range(len(group)):
        left, right = signals(rows[i])
        new = judge.update(rows[i], left, right, times[i])
        for name, _ in new:
            last, verdict_until = name, times[i] + _VERDICT_HOLD_SECONDS
            total_verdicts += 1
        display = "Analyzing" if _is_analyzing(judge.in_progress, times[i], verdict_until) else last
        frames += 1
        analyzing_frames += display == "Analyzing"
        if new:
            # the verdict must be on screen on the very frame it arrives, and for the hold time after
            end = times[i] + _VERDICT_HOLD_SECONDS
            j, ok = i, True
            while j < len(group) and times[j] < end:
                d = "Analyzing" if _is_analyzing(judge.in_progress, times[j], verdict_until) else last
                ok &= d == last
                j += 1
            shown_verdicts += ok
print(f"{workout}: {total_verdicts} reps judged; verdict visible for >= {_VERDICT_HOLD_SECONDS}s on screen: "
      f"{shown_verdicts}/{total_verdicts}; 'Analyzing' shown {analyzing_frames / frames:.0%} of the time while moving")
