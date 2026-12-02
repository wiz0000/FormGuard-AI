import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_synthetic_dataset import SOURCES, clean_real  # noqa: E402
from workout_monitor.march import LiftConfig, segment_lifts  # noqa: E402

WORKOUT = "Standing Leg Raises"
d, report = clean_real(WORKOUT, SOURCES[WORKOUT])
print({k: v for k, v in report.items() if "drop" in k or "split" in k or "kept" in k})
print(d.groupby("label").source_video.nunique().to_dict())
videos = [(label, video, g.sort_values("timestamp_ms")) for (label, video), g in d.groupby(["label", "source_video"])]

rows = []
for label, video, g in videos:
    l, r = g.left_ankle_lateral.to_numpy(), g.right_ankle_lateral.to_numpy()
    secs = (g.timestamp_ms.max() - g.timestamp_ms.min()) / 1000
    rows.append(dict(label=label[:12], video=video[-10:-4], secs=round(secs), L_p5=round(np.percentile(l, 5), 2), L_p95=round(np.percentile(l, 95), 2),
                     R_p5=round(np.percentile(r, 5), 2), R_p95=round(np.percentile(r, 95), 2),
                     lean_med=round(g.torso_lean_x.median(), 2), lean_range=round(np.percentile(g.torso_lean_x, 95) - np.percentile(g.torso_lean_x, 5), 2)))
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string())

for enter, large in ((0.15, 0.5), (0.25, 0.5), (0.25, 0.8), (0.4, 0.8)):
    cfg = LiftConfig(enter=enter, large_excursion=large, max_seconds=8.0)
    out = []
    for label, video, g in videos:
        t = g.timestamp_ms.to_numpy() / 1000.0
        ev = segment_lifts(t, g.left_ankle_lateral.to_numpy(), g.right_ankle_lateral.to_numpy(), cfg)
        out.append(dict(label=label, reps=len(ev), per_min=60 * len(ev) / (t[-1] - t[0]),
                        exc=np.median([e.excursion for e in ev]) if ev else np.nan,
                        peak=np.median([e.peak_value for e in ev]) if ev else np.nan,
                        dur=np.median([e.end_s - e.start_s for e in ev]) if ev else np.nan,
                        left=np.mean([e.side == "left" for e in ev]) if ev else np.nan))
    print(f"\nenter={enter} large={large}\n", pd.DataFrame(out).groupby("label").agg(videos=("reps", "size"), reps=("reps", "sum"),
          per_min=("per_min", "median"), exc=("exc", "median"), peak=("peak", "median"), dur=("dur", "median"), left_frac=("left", "median")).round(2))
