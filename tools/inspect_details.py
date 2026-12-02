import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_datasets import FEATURES, load_clean  # noqa: E402
from workout_monitor.features import extract_feature_map  # noqa: E402
from workout_monitor.pose import PosePoint  # noqa: E402

SQ = r"D:\THESIS SCRAP\Thesis Final 3\datasets\squat.csv"
WS = r"D:\THESIS SCRAP\Thesis Final 3\datasets\wall_sit.csv"

sq, _ = load_clean(SQ)
print("squat workout values:", sq.workout.value_counts().to_dict())
v = sq.groupby("source_video").agg(n=("rep_id", "size"), t0=("timestamp_ms", "min"), t1=("timestamp_ms", "max"))
v["fps"] = v.n / ((v.t1 - v.t0) / 1000)
print(v.describe().round(1))
one = sq[sq.source_video == sq.source_video.iloc[0]].sort_values("timestamp_ms")
print("median dt ms:", one.timestamp_ms.diff().median(), "rep_ids in video:", one.rep_id.nunique())
print("knee angle range (deg):", (one.left_knee_angle * 180).min().round(1), (one.left_knee_angle * 180).max().round(1))

ws, _ = load_clean(WS)
mv = ws.groupby("source_video").label.nunique()
bad = mv[mv > 1].index.tolist()
print("wall-sit multi-label videos:", bad)
for b in bad:
    print(ws[ws.source_video == b].groupby(["label", "rep_id"]).size())

# Does recomputing derived features from stored landmarks reproduce the stored ones?
row = sq.iloc[1000]
pts = [
    PosePoint(row[f"landmark_{i}_x"], row[f"landmark_{i}_y"], row[f"landmark_{i}_z"], row[f"landmark_{i}_visibility"])
    for i in range(33)
]
rec = extract_feature_map(pts)
cols = ["shoulder_width", "hip_width", "knee_width", "ankle_width", "shoulder_tilt", "hip_tilt",
        "left_knee_height", "left_ankle_lateral", "left_elbow_knee_distance", "left_wrist_travel",
        "mean_visibility", "torso_lean_x", "torso_lean_z", "left_knee_angle", "left_hip_angle"]
for c in cols:
    print(f"{c:28s} stored={row[c]: .4f} recomputed={rec[c]: .4f}")
