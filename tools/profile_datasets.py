"""Profile collected pose datasets: schema, class balance, and corrupted rows."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workout_monitor.features import FEATURE_NAMES  # noqa: E402

META = ["workout", "label", "rep_id", "source_video", "frame_index", "timestamp_ms", "created_utc"]
FEATURES = list(FEATURE_NAMES)


def load_clean(path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load a dataset, dropping structurally malformed or non-numeric rows."""
    raw = pd.read_csv(path, on_bad_lines="skip", low_memory=False)
    stats = {"loaded": len(raw)}
    numeric = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = numeric.isna().any(axis=1) | ~numeric.abs().lt(1e6).all(axis=1)
    stats["non_numeric_or_nan"] = int(bad.sum())
    clean = raw.loc[~bad].copy()
    clean[FEATURES] = numeric.loc[~bad].astype("float32")
    for column in ("frame_index", "timestamp_ms"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.dropna(subset=["label", "rep_id", "source_video", "timestamp_ms"])
    stats["kept"] = len(clean)
    return clean, stats


def main(paths: list[str]) -> None:
    pd.set_option("display.width", 200)
    for path in paths:
        clean, stats = load_clean(path)
        print(f"\n== {Path(path).name}  {stats}")
        print("workouts:", clean.workout.unique().tolist())
        grouped = clean.groupby("label").agg(
            rows=("rep_id", "size"), reps=("rep_id", "nunique"), videos=("source_video", "nunique")
        )
        grouped["rows/rep"] = (grouped.rows / grouped.reps).round(1)
        print(grouped)
        per_video = clean.groupby("source_video").label.nunique()
        print("videos with >1 label:", int((per_video > 1).sum()), "of", len(per_video))


if __name__ == "__main__":
    main(sys.argv[1:])
