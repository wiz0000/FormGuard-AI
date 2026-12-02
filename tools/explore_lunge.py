import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_synthetic_dataset import SOURCES, clean_real  # noqa: E402
from workout_monitor.march import LiftConfig, segment_lifts  # noqa: E402

d, report = clean_real("Static Lunges", SOURCES["Static Lunges"])
print({k: v for k, v in report.items() if "drop" in k or "split" in k or "kept" in k})
print(d.groupby("label").source_video.nunique().to_dict())
rows = []
videos = []
for (label, video), g in d.groupby(["label", "source_video"]):
    g = g.sort_values("timestamp_ms")
    l, r = g.left_knee_angle.to_numpy() * 180, g.right_knee_angle.to_numpy() * 180
    secs = (g.timestamp_ms.max() - g.timestamp_ms.min()) / 1000
    videos.append((label, video, g))
    rows.append(dict(label=label[:14], video=video[-10:-4], n=len(g), secs=round(secs, 1),
                     L_p5=round(np.percentile(l, 5)), L_p50=round(np.percentile(l, 50)), L_p95=round(np.percentile(l, 95)),
                     R_p5=round(np.percentile(r, 5)), R_p50=round(np.percentile(r, 50)), R_p95=round(np.percentile(r, 95))))
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string())

for enter in (0.05, 0.08, 0.12):
    cfg = LiftConfig(enter=enter, large_excursion=10.0, min_seconds=0.4, max_seconds=8.0)
    out = []
    for label, video, g in videos:
        t = g.timestamp_ms.to_numpy() / 1000.0
        depth = 1.0 - np.minimum(g.left_knee_angle.to_numpy(), g.right_knee_angle.to_numpy())  # most bent knee
        ev = segment_lifts(t, depth, np.full_like(depth, np.nan), cfg)
        out.append(dict(label=label, reps=len(ev), per_min=60 * len(ev) / (t[-1] - t[0]),
                        exc=np.median([e.excursion for e in ev]) if ev else np.nan,
                        dur=np.median([e.end_s - e.start_s for e in ev]) if ev else np.nan))
    print(f"\nenter={enter}\n", pd.DataFrame(out).groupby("label").agg(videos=("reps", "size"), reps=("reps", "sum"),
          per_min=("per_min", "median"), exc_deg=("exc", lambda x: np.median(x) * 180), dur=("dur", "median")).round(1))
