"""Build the Good reference values that measured corrections compare against.

For every workout, each real repetition in ``datasets/<workout>.csv`` (synthetic ones
are skipped) is measured with the functions in ``workout_monitor/corrections.py``.
The typical (median) Good value of each measurement is saved to
``trained_models/<workout>_corrections.json``, with the spread of every posture.

It also checks the advice on the real faulty reps: how often the measurement points
toward Good by at least 5 cm or 5 degrees (so a number is given) and the typical
amount suggested. Run it again after retraining or adding videos.

Usage: python tools/build_corrections.py [--height 160]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workout_monitor.config import DATASETS_DIR, WORKOUT_CLASSES, ensure_runtime_directories, slugify  # noqa: E402
from workout_monitor.corrections import (  # noqa: E402
    CORRECTIONS,
    DEFAULT_USER_HEIGHT_CM,
    MEASURES,
    CorrectionAdvisor,
    corrections_path,
)
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.synthetic import SYNTHETIC_PREFIX  # noqa: E402


def real_reps(workout: str) -> list[tuple[str, np.ndarray]]:
    frame = pd.read_csv(DATASETS_DIR / f"{slugify(workout)}.csv", low_memory=False)
    frame = frame[~frame["source_video"].astype(str).str.startswith(SYNTHETIC_PREFIX)]
    reps = []
    for _, rep in frame.groupby("rep_id", sort=False):
        rep = rep.sort_values("timestamp_ms")
        reps.append((str(rep["label"].iloc[0]), rep[list(FEATURE_NAMES)].to_numpy(np.float64)))
    return reps


def build(workout: str, height_cm: float) -> dict:
    corrections = CORRECTIONS.get(workout, {})
    measures = sorted({part.measure for c in corrections.values()
                       for part in (c.primary, c.secondary) if part is not None})
    reps = real_reps(workout)
    values = {name: {} for name in measures}
    for label, rows in reps:
        for name in measures:
            values[name].setdefault(label, []).append(MEASURES[name][0](rows))
    reference = {
        "workout": workout,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "source": f"real repetitions in datasets/{slugify(workout)}.csv",
        "measures": {
            name: {
                "unit": MEASURES[name][1],
                **{label: {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                           "p75": float(np.percentile(v, 75)), "n": len(v)}
                   for label, v in by_label.items()},
            }
            for name, by_label in values.items()
        },
    }

    # Check the advice on real faulty reps.
    advisor = CorrectionAdvisor(workout, height_cm, reference)
    checks = {}
    for label, correction in corrections.items():
        if correction.primary is None:
            continue
        fault_reps = [rows for rep_label, rows in reps if rep_label == label]
        advice = [advisor.advise(label, rows) for rows in fault_reps]
        with_number = [text for text in advice if text and text != correction.fallback]
        checks[label] = {"reps": len(fault_reps), "with_number": len(with_number),
                         "example": with_number[len(with_number) // 2] if with_number else correction.fallback}
    reference["advice_check"] = checks
    return reference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--height", type=float, default=DEFAULT_USER_HEIGHT_CM,
                        help="user height (cm) used only for the printed check")
    args = parser.parse_args()
    ensure_runtime_directories()
    for workout in WORKOUT_CLASSES:
        if not (DATASETS_DIR / f"{slugify(workout)}.csv").is_file():
            print(f"{workout}: no dataset, skipped")
            continue
        reference = build(workout, args.height)
        corrections_path(workout).write_text(json.dumps(reference, indent=2), encoding="utf-8")
        print(f"\n{workout.upper()}")
        for name, stats in reference["measures"].items():
            unit = "deg" if stats["unit"] == "deg" else "torso lengths"
            medians = ", ".join(f"{label} {s['median']:.2f}" for label, s in stats.items() if label != "unit")
            print(f"  {name} ({unit}) medians: {medians}")
        for label, check in reference["advice_check"].items():
            share = check["with_number"] / max(check["reps"], 1)
            print(f"  {label}: numbered advice for {check['with_number']}/{check['reps']} real reps "
                  f"({share:.0%}); e.g. \"{check['example']}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
