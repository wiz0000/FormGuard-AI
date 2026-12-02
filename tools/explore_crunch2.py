import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_synthetic_dataset import SOURCES, clean_real  # noqa: E402
from workout_monitor.march import LiftConfig, segment_lifts  # noqa: E402

d, report = clean_real("Standing Side Crunches", SOURCES["Standing Side Crunches"])
print({k: v for k, v in report.items() if "drop" in k or "split" in k or "kept" in k})
print(d.groupby("label").source_video.nunique().to_dict())
videos = [(label, video, g.sort_values("timestamp_ms")) for (label, video), g in d.groupby(["label", "source_video"])]

for enter, large in ((0.25, 0.6), (0.35, 0.6), (0.35, 0.9), (0.5, 0.9)):
    cfg = LiftConfig(enter=enter, large_excursion=large)
    rows = []
    for label, video, g in videos:
        t = g.timestamp_ms.to_numpy() / 1000.0
        ev = segment_lifts(t, -g.left_elbow_knee_distance.to_numpy(), -g.right_elbow_knee_distance.to_numpy(), cfg)
        rows.append(dict(label=label, secs=t[-1] - t[0], n=len(ev),
                         per_min=60 * len(ev) / (t[-1] - t[0]),
                         exc=np.median([e.excursion for e in ev]) if ev else np.nan,
                         dur=np.median([e.end_s - e.start_s for e in ev]) if ev else np.nan,
                         left=np.mean([e.side == "left" for e in ev]) if ev else np.nan))
    r = pd.DataFrame(rows).groupby("label").agg(videos=("n", "size"), lifts=("n", "sum"), per_min=("per_min", "median"),
                                                 exc=("exc", "median"), dur=("dur", "median"), left_frac=("left", "median")).round(2)
    print(f"\nenter={enter} large={large}\n{r}")
