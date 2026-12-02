"""Build cleaned + synthetically augmented training CSVs from collected datasets.

Real rows are cleaned but otherwise untouched.  Synthetic rows are appended with
``synthetic|<parent>|<n>`` ids so the trainer can keep them out of validation and
testing and never mix a held-out video's derivatives into training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from profile_datasets import FEATURES, META, load_clean  # noqa: E402
from workout_monitor.batch import detect_dynamic_repetitions  # noqa: E402
from workout_monitor.config import WORKOUT_CLASSES, slugify  # noqa: E402
from workout_monitor.crunch import CRUNCH_LIFT  # noqa: E402
from workout_monitor.leg_raise import LEG_RAISE_LIFT  # noqa: E402
from workout_monitor.lunge import LUNGE_LIFT  # noqa: E402
from workout_monitor.march import MARCH_LIFT, segment_lifts, window_indexes  # noqa: E402
from workout_monitor.synthetic import augment_sequence, synthetic_id  # noqa: E402

SOURCES = {
    "Squat": r"D:\THESIS SCRAP\Thesis Final 3\datasets\squat.csv",
    "Standing March": r"D:\THESIS SCRAP\Thesis Final 3\datasets\standing_march.csv",
    "Wall Sit": r"D:\THESIS SCRAP\Thesis Final 3\datasets\wall_sit.csv",
    "Standing Leg Raises": r"D:\THESIS SCRAP\Thesis FInal 2\datasets\standing_leg_raises.csv",
    "Standing Side Crunches": r"D:\THESIS SCRAP\Thesis FInal 2\datasets\standing_side_crunches.csv",
    "Static Lunges": r"D:\THESIS SCRAP\Thesis FInal 2\datasets\static_lunges.csv",
}
SAMPLE_STEP = 3  # 30 fps -> 10 Hz, the rate the app uses for repetition windows
BOTTOM_RADIUS = 3  # seven samples centred on the lowest point of each squat


def clean_real(workout: str, path: str) -> tuple[pd.DataFrame, dict]:
    frame, stats = load_clean(path)
    report = dict(stats)
    report["workout_value_fixed"] = int((frame["workout"] != workout).sum())
    frame["workout"] = workout
    unknown = ~frame["label"].isin(WORKOUT_CLASSES[workout])
    report["unknown_label_rows_dropped"] = int(unknown.sum())
    frame = frame.loc[~unknown].copy()

    labels_per_video = frame.groupby("source_video")["label"].nunique()
    mixed = set(labels_per_video[labels_per_video > 1].index)
    report["mixed_label_videos_split"] = len(mixed)
    if mixed:
        mask = frame["source_video"].isin(mixed)
        frame.loc[mask, "source_video"] = frame.loc[mask, "source_video"] + "#" + frame.loc[mask, "label"]

    frame = frame.sort_values(["source_video", "rep_id", "timestamp_ms"]).drop_duplicates(
        ["rep_id", "timestamp_ms"]
    )
    sizes = frame.groupby(["source_video", "label", "rep_id"])["rep_id"].transform("size")
    video_sizes = frame.groupby(["source_video", "label"])["rep_id"].transform("size")
    tiny = (sizes < 8) | (video_sizes < 8)
    report["tiny_groups_dropped"] = int(tiny.sum())
    frame = frame.loc[~tiny].reset_index(drop=True)
    return frame, report


def squat_repetitions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Cut each whole-video squat recording into individual bottom-centred repetitions."""
    pieces: list[pd.DataFrame] = []
    no_rep_videos = 0
    for (video, rep), group in frame.groupby(["source_video", "rep_id"], sort=False):
        group = group.sort_values("timestamp_ms")
        timestamps = group["timestamp_ms"].to_numpy()
        grid = np.arange(timestamps[0], timestamps[-1] + 1, 1000.0 / 10.0)
        index = np.unique(np.searchsorted(timestamps, grid).clip(0, len(group) - 1))
        sampled = group.iloc[index].reset_index(drop=True)
        knee = (sampled["left_knee_angle"] + sampled["right_knee_angle"]).to_numpy() * 90.0
        windows, _, _ = detect_dynamic_repetitions(sampled["timestamp_ms"].to_numpy(), knee)
        kept = 0
        for window in windows:
            start = max(window.start_index, window.bottom_index - BOTTOM_RADIUS)
            stop = min(window.end_index, window.bottom_index + BOTTOM_RADIUS)
            chunk = sampled.iloc[start : stop + 1].copy()
            if len(chunk) < 5:
                continue
            chunk["rep_id"] = f"{rep}_r{kept}"
            pieces.append(chunk)
            kept += 1
        no_rep_videos += kept == 0
    reps = pd.concat(pieces, ignore_index=True)
    return reps, {"videos_without_reps": no_rep_videos, "repetitions": int(reps["rep_id"].nunique())}


def march_signals(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return group["left_knee_height"], group["right_knee_height"]


def crunch_signals(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return -group["left_elbow_knee_distance"], -group["right_elbow_knee_distance"]


def leg_raise_signals(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return group["left_ankle_lateral"], group["right_ankle_lateral"]


def lunge_signals(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    depth = 1.0 - np.minimum(group["left_knee_angle"], group["right_knee_angle"])  # the more-bent knee
    return depth, pd.Series(np.nan, index=group.index)


def lift_windows(frame: pd.DataFrame, signals, config) -> tuple[pd.DataFrame, dict]:
    """Cut each recording into one window per detected repetition (leg lift or crunch)."""
    pieces: list[pd.DataFrame] = []
    per_video: dict[str, int] = {}
    for (video, _), group in frame.groupby(["source_video", "rep_id"], sort=False):
        group = group.sort_values("timestamp_ms").reset_index(drop=True)
        times = group["timestamp_ms"].to_numpy() / 1000.0
        left, right = signals(group)
        events = segment_lifts(times, left, right, config)
        for number, event in enumerate(events):
            indexes = window_indexes(times, event)
            if not len(indexes):
                continue
            chunk = group.iloc[indexes].copy()
            chunk["rep_id"] = f"{video}_w{number}"
            pieces.append(chunk)
            per_video[video] = per_video.get(video, 0) + 1
    windows = pd.concat(pieces, ignore_index=True)
    return windows, {"windows_per_video": per_video, "windows": int(windows["rep_id"].nunique())}


def variants_needed(units: int, target: int, cap: int) -> int:
    return int(min(cap, max(1, math.ceil(target / max(units, 1)))))


def synthesize(
    real: pd.DataFrame, workout: str, seed: int, unit: str, stride: int, target: int, cap: int
) -> tuple[pd.DataFrame, dict]:
    """Create balanced synthetic units from real units (videos, or squat repetitions)."""
    rng = np.random.default_rng(seed)
    units_per_label = real.groupby("label")[unit].nunique().to_dict()
    target = max(target, 2 * max(units_per_label.values()))
    frames: list[pd.DataFrame] = []
    variants_per_label = {label: variants_needed(count, target, cap) for label, count in units_per_label.items()}

    for (label, parent_unit), group in real.groupby(["label", unit], sort=False):
        features = group[FEATURES].to_numpy(np.float64)
        for variant in range(variants_per_label[label]):
            offset = int(rng.integers(0, stride)) if stride > 1 else 0
            chosen = slice(offset, None, stride)
            augmented = augment_sequence(features[chosen], rng)
            meta = group.iloc[chosen][META].copy().reset_index(drop=True)
            meta["workout"] = workout
            meta["source_video"] = synthetic_id(str(group["source_video"].iloc[0]), variant)
            meta["rep_id"] = synthetic_id(str(group["rep_id"].iloc[0]), variant)
            meta["created_utc"] = "synthetic"
            frames.append(pd.concat([meta, pd.DataFrame(augmented, columns=FEATURES)], axis=1))
    synthetic = pd.concat(frames, ignore_index=True)
    return synthetic, {
        "units_per_label": {k: int(v) for k, v in units_per_label.items()},
        "variants_per_unit": {k: int(v) for k, v in variants_per_label.items()},
        "synthetic_rows": len(synthetic),
    }


def build(workout: str, source: str, out_dir: Path, seed: int) -> dict:
    real, report = clean_real(workout, source)
    report["real_rows_after_cleaning"] = len(real)
    if workout == "Squat":
        real, squat_report = squat_repetitions(real)
        report.update(squat_report)
        unit, stride, target, cap = "rep_id", 1, 120, 24
    elif workout in ("Standing March", "Standing Side Crunches", "Static Lunges", "Standing Leg Raises"):
        if workout == "Standing March":
            real, window_report = lift_windows(real, march_signals, MARCH_LIFT)
        elif workout == "Standing Side Crunches":
            real, window_report = lift_windows(real, crunch_signals, CRUNCH_LIFT)
        elif workout == "Standing Leg Raises":
            real, window_report = lift_windows(real, leg_raise_signals, LEG_RAISE_LIFT)
        else:
            real, window_report = lift_windows(real, lunge_signals, LUNGE_LIFT)
        report.update(window_report)
        unit, stride, target, cap = "rep_id", 1, 300, 6
    else:
        unit, stride, target, cap = "source_video", SAMPLE_STEP, 60, 20
    report["real_rows_used"] = len(real)
    report["real_units_per_label"] = {k: int(v) for k, v in real.groupby("label")[unit].nunique().items()}
    synthetic, synth_report = synthesize(real, workout, seed, unit, stride, target, cap)
    report.update(synth_report)

    combined = pd.concat([real[META + FEATURES], synthetic[META + FEATURES]], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slugify(workout)}.csv"
    combined.to_csv(path, index=False, float_format="%.6g")
    report["output"] = str(path)
    report["output_mb"] = round(path.stat().st_size / 1e6, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workout", choices=tuple(SOURCES))
    args = parser.parse_args()
    report_path = args.out / "build_report.json"
    try:
        reports = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    except ValueError:
        reports = {}
    for workout, source in SOURCES.items():
        if args.workout and workout != args.workout:
            continue
        print(f"Building {workout} ...", flush=True)
        reports[workout] = build(workout, source, args.out, args.seed)
        print(json.dumps(reports[workout], indent=2), flush=True)
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
