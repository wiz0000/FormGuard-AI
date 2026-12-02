import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workout_monitor.march import segment_lifts, window_indexes  # noqa: E402
from workout_monitor.synthetic import is_synthetic  # noqa: E402

d = pd.read_csv(r"C:\claude\datasets\standing_march.csv", usecols=[
    "label", "rep_id", "source_video", "timestamp_ms", "left_knee_height", "right_knee_height"])
d = d[~d.source_video.map(is_synthetic)]
rows = []
for (label, video), g in d.groupby(["label", "source_video"]):
    g = g.sort_values("timestamp_ms")
    t = g.timestamp_ms.to_numpy() / 1000.0
    events = segment_lifts(t, g.left_knee_height, g.right_knee_height)
    usable = [e for e in events if len(window_indexes(t, e))]
    rows.append(dict(label=label[:22], video=video[-10:], lifts=len(events), usable=len(usable),
                     left=sum(e.side == "left" for e in events), right=sum(e.side == "right" for e in events),
                     peak_med=round(float(np.median([e.peak_value for e in events])), 2) if events else None,
                     exc_med=round(float(np.median([e.excursion for e in events])), 2) if events else None,
                     dur_med=round(float(np.median([e.end_s - e.start_s for e in events])), 2) if events else None))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string())
