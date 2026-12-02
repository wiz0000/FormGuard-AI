"""Build the training CSVs from the extracted video frames (tools/extract_videos.py).

For each workout this tool:

1. loads every extracted video (``datasets/raw/<workout>/<posture>/*.csv``);
2. cleans frames, using quality rules only (never the label):
   * drops frames where the body parts the workout needs are poorly visible;
   * drops tracking glitches (a frame whose skeleton jumps far from its neighbours);
   * drops whole videos with too little usable footage left;
3. cuts each video into repetitions with the same detectors the live app uses
   (squat bottoms, leg lifts, crunches, lunge dips, leg raises), or, for the Wall Sit
   hold, into 2-second clips, and drops reps that are poorly visible or, for the
   Wall Sit, clips where the person is still moving into or out of the hold;
4. tops every posture up to at least ``--min-reps`` repetitions (default 250) with
   synthetic copies of real repetitions (``synthetic|<parent>|<n>`` ids; the trainers
   keep them out of every validation/test score);
5. writes ``datasets/<workout>.csv`` and ``datasets/build_report.json``.

Usage:
    python tools/build_video_dataset.py
    python tools/build_video_dataset.py --workout "Wall Sit"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_synthetic_dataset import (  # noqa: E402
    crunch_signals,
    leg_raise_signals,
    lift_windows,
    lunge_signals,
    march_signals,
    squat_repetitions,
)
from workout_monitor.config import DATASETS_DIR, WORKOUT_CLASSES, slugify  # noqa: E402
from workout_monitor.crunch import CRUNCH_LIFT  # noqa: E402
from workout_monitor.dataset import DATASET_COLUMNS, METADATA_COLUMNS  # noqa: E402
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.leg_raise import LEG_RAISE_LIFT  # noqa: E402
from workout_monitor.lunge import LUNGE_LIFT  # noqa: E402
from workout_monitor.march import MARCH_LIFT  # noqa: E402
from workout_monitor.synthetic import augment_sequence, synthetic_id  # noqa: E402

RAW_DIR = DATASETS_DIR / "raw"
FEATURES = list(FEATURE_NAMES)
META = list(METADATA_COLUMNS)

SIDE_VIEW = {"Squat", "Static Lunges", "Wall Sit"}
LEFT_BODY = (11, 23, 25, 27)  # shoulder, hip, knee, ankle
RIGHT_BODY = (12, 24, 26, 28)
MIN_VISIBILITY = 0.5  # mean visibility of the needed body parts
GLITCH_JUMP = 0.2  # torso lengths from the local median skeleton (99.9% of real frames stay under 0.1)
MIN_USABLE_FRACTION = 0.6
MIN_USABLE_SECONDS = 3.0
WALL_SIT_CLIP_SECONDS = 2.0
WALL_SIT_SAMPLE_HZ = 10.0
WALL_SIT_MAX_KNEE_RANGE_DEG = 25.0  # a clip moving more than this is not a steady hold

# Per-workout minimums that override --min-reps. Static Lunges has the fewest real reps
# (515), so topping it up to 250 made a third of its training data synthetic and lowered
# its cross-validated accuracy from 93.4% to 90.9%; 200 is kept for it.
MIN_REPS_OVERRIDE = {"Static Lunges": 200}

SEGMENTERS = {
    "Standing March": (march_signals, MARCH_LIFT),
    "Standing Side Crunches": (crunch_signals, CRUNCH_LIFT),
    "Standing Leg Raises": (leg_raise_signals, LEG_RAISE_LIFT),
    "Static Lunges": (lunge_signals, LUNGE_LIFT),
}


# --------------------------------------------------------------------------- loading


def load_raw(workout: str) -> pd.DataFrame:
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    paths = [Path(item["out"]) for item in manifest if item["workout"] == workout]
    present = [path for path in paths if path.is_file()]
    if not present:
        raise SystemExit(f"No extracted videos for {workout}. Run tools/extract_videos.py first.")
    if len(present) < len(paths):
        print(f"  warning: {len(paths) - len(present)} {workout} videos are not extracted yet", flush=True)
    dtypes = {name: "float32" for name in FEATURES}
    frames = [pd.read_csv(path, dtype=dtypes) for path in present]
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
    return frame.sort_values(["source_video", "timestamp_ms"]).reset_index(drop=True)


# --------------------------------------------------------------------------- cleaning


def _visibility(frame: pd.DataFrame, indexes: tuple[int, ...]) -> np.ndarray:
    return frame[[f"landmark_{i}_visibility" for i in indexes]].to_numpy().mean(axis=1)


def frame_quality(frame: pd.DataFrame, workout: str) -> tuple[np.ndarray, np.ndarray]:
    """(visible enough, not a glitch) per frame."""
    left, right = _visibility(frame, LEFT_BODY), _visibility(frame, RIGHT_BODY)
    # Side-on, the far side is hidden behind the near one, so only the clearer side must be visible.
    visible = (np.maximum(left, right) if workout in SIDE_VIEW else np.minimum(left, right)) >= MIN_VISIBILITY

    keys = [f"landmark_{i}_{axis}" for i in LEFT_BODY + RIGHT_BODY for axis in ("x", "y")]
    stable = np.ones(len(frame), dtype=bool)
    for _, index in frame.groupby("source_video", sort=False).groups.items():
        coords = frame.loc[index, keys]
        median = coords.rolling(5, center=True, min_periods=1).median()
        diff = (coords - median).to_numpy().reshape(len(coords), -1, 2)
        jump = np.linalg.norm(diff, axis=2).mean(axis=1)
        stable[frame.index.get_indexer(index)] = jump <= GLITCH_JUMP
    return visible, stable


def clean_frames(frame: pd.DataFrame, workout: str, report: dict) -> pd.DataFrame:
    report["videos"] = int(frame["source_video"].nunique())
    report["frames_with_pose"] = len(frame)
    visible, stable = frame_quality(frame, workout)
    report["frames_dropped_low_visibility"] = int((~visible).sum())
    report["frames_dropped_glitch"] = int((visible & ~stable).sum())
    kept = frame.loc[visible & stable]

    usable = kept.groupby("source_video").size()
    total = frame.groupby("source_video").size()
    duration = frame.groupby("source_video")["timestamp_ms"].agg(lambda t: (t.max() - t.min()) / 1000.0)
    fraction = (usable / total).reindex(total.index).fillna(0.0)
    seconds = (fraction * duration).fillna(0.0)
    bad = fraction.index[(fraction < MIN_USABLE_FRACTION) | (seconds < MIN_USABLE_SECONDS)]
    report["videos_dropped_too_little_usable_footage"] = sorted(map(str, bad))
    return kept.loc[~kept["source_video"].isin(bad)].reset_index(drop=True)


# --------------------------------------------------------------------------- segmentation


def wall_sit_clips(frame: pd.DataFrame, report: dict) -> pd.DataFrame:
    """2-second clips at 10 Hz from each hold, keeping only steady ones."""
    pieces: list[pd.DataFrame] = []
    moving = 0
    for video, group in frame.groupby("source_video", sort=False):
        group = group.sort_values("timestamp_ms")
        times = group["timestamp_ms"].to_numpy(dtype=float)
        grid = np.arange(times[0], times[-1] + 1, 1000.0 / WALL_SIT_SAMPLE_HZ)
        index = np.unique(np.searchsorted(times, grid).clip(0, len(group) - 1))
        sampled = group.iloc[index]
        clip_of = ((sampled["timestamp_ms"] - times[0]) // (WALL_SIT_CLIP_SECONDS * 1000)).astype(int)
        for number, clip in sampled.groupby(clip_of.to_numpy()):
            if len(clip) < 0.75 * WALL_SIT_CLIP_SECONDS * WALL_SIT_SAMPLE_HZ:
                continue
            knee = (clip[["left_knee_angle", "right_knee_angle"]].min(axis=1) * 180.0).to_numpy()
            if np.ptp(knee) > WALL_SIT_MAX_KNEE_RANGE_DEG:
                moving += 1
                continue
            clip = clip.copy()
            clip["rep_id"] = f"{video}_c{number}"
            pieces.append(clip)
    report["clips_dropped_not_steady"] = moving
    return pd.concat(pieces, ignore_index=True)


def segment(frame: pd.DataFrame, workout: str, report: dict) -> pd.DataFrame:
    if workout == "Squat":
        reps, info = squat_repetitions(frame)
        report["videos_without_reps"] = info["videos_without_reps"]
    elif workout == "Wall Sit":
        reps = wall_sit_clips(frame, report)
    else:
        signals, config = SEGMENTERS[workout]
        reps, _ = lift_windows(frame, signals, config)
    found = reps.groupby("source_video")["rep_id"].nunique()
    report["videos_without_reps"] = sorted(set(frame["source_video"]) - set(found.index))

    # Rep-level quality: the needed body parts must be clearly visible across the rep.
    left, right = _visibility(reps, LEFT_BODY), _visibility(reps, RIGHT_BODY)
    visibility = np.maximum(left, right) if workout in SIDE_VIEW else np.minimum(left, right)
    per_rep = pd.Series(visibility, index=reps.index).groupby(reps["rep_id"]).mean()
    poor = per_rep.index[per_rep < 0.6]
    report["reps_dropped_low_visibility"] = len(poor)
    return reps.loc[~reps["rep_id"].isin(poor)].reset_index(drop=True)


# --------------------------------------------------------------------------- synthetic


def top_up(real: pd.DataFrame, workout: str, minimum: int, seed: int) -> pd.DataFrame:
    """Synthetic repetitions until every posture has at least ``minimum``, spread evenly over real reps."""
    rng = np.random.default_rng(seed)
    pieces: list[pd.DataFrame] = []
    for label, group in real.groupby("label", sort=False):
        reps = [rep for _, rep in group.groupby("rep_id", sort=False)]
        needed = max(0, minimum - len(reps))
        order = rng.permutation(len(reps))
        for number in range(needed):
            parent = reps[order[number % len(reps)]]
            variant = number // len(reps)
            augmented = augment_sequence(parent[FEATURES].to_numpy(np.float64), rng)
            meta = parent[META].reset_index(drop=True).copy()
            meta["workout"] = workout
            meta["source_video"] = synthetic_id(str(parent["source_video"].iloc[0]), variant)
            meta["rep_id"] = synthetic_id(str(parent["rep_id"].iloc[0]), variant)
            meta["created_utc"] = "synthetic"
            pieces.append(pd.concat([meta, pd.DataFrame(augmented, columns=FEATURES)], axis=1))
    return pd.concat(pieces, ignore_index=True) if pieces else real.iloc[0:0]


# --------------------------------------------------------------------------- build


def build(workout: str, minimum: int, seed: int) -> dict:
    report: dict = {}
    frame = load_raw(workout)
    frame = clean_frames(frame, workout, report)
    reps = segment(frame, workout, report)

    report["real_reps_per_posture"] = {
        label: int(reps.loc[reps["label"] == label, "rep_id"].nunique()) for label in WORKOUT_CLASSES[workout]
    }
    report["real_videos_per_posture"] = {
        label: int(reps.loc[reps["label"] == label, "source_video"].nunique()) for label in WORKOUT_CLASSES[workout]
    }
    synthetic = top_up(reps, workout, minimum, seed)
    report["synthetic_reps_per_posture"] = {
        label: int(synthetic.loc[synthetic["label"] == label, "rep_id"].nunique()) for label in WORKOUT_CLASSES[workout]
    }
    missing = [label for label, count in report["real_reps_per_posture"].items() if count == 0]
    if missing:
        raise SystemExit(f"{workout}: no usable repetitions for {missing}")

    columns = list(DATASET_COLUMNS)
    combined = pd.concat([reps[columns], synthetic[columns]], ignore_index=True)
    path = DATASETS_DIR / f"{slugify(workout)}.csv"
    combined.to_csv(path, index=False, float_format="%.6g")
    report["rows"] = len(combined)
    report["output"] = str(path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workout", choices=tuple(WORKOUT_CLASSES))
    parser.add_argument("--min-reps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report_path = DATASETS_DIR / "build_report.json"
    reports = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    for workout in WORKOUT_CLASSES:
        if args.workout and workout != args.workout:
            continue
        print(f"Building {workout} ...", flush=True)
        minimum = MIN_REPS_OVERRIDE.get(workout, args.min_reps)
        reports[workout] = build(workout, minimum, args.seed)
        reports[workout]["min_reps"] = minimum
        summary = {k: v for k, v in reports[workout].items() if not isinstance(v, list)}
        summary.update({k: len(v) for k, v in reports[workout].items() if isinstance(v, list)})
        print(json.dumps(summary, indent=2), flush=True)
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
