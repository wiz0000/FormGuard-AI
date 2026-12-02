"""Compare real-only vs real+synthetic training on held-out REAL recordings only."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["FORMGUARD_MODELS_DIR"] = tempfile.mkdtemp(prefix="formguard-eval-")  # never touch trained_models
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from workout_monitor.config import WORKOUT_CLASSES, slugify  # noqa: E402
from workout_monitor.ml import train_workout  # noqa: E402

DATASETS = ROOT / "datasets"
SEEDS = (11, 22, 33)


def main() -> None:
    selected = sys.argv[1:] or list(WORKOUT_CLASSES)
    summary: dict[str, dict] = {}
    for workout in selected:
        path = DATASETS / f"{slugify(workout)}.csv"
        if not path.is_file():
            print(f"skip {workout}: {path} not built")
            continue
        summary[workout] = {}
        for mode, use_synthetic in (("real_only", False), ("real+synthetic", True)):
            scores = []
            for seed in SEEDS:
                result = train_workout(path, workout, seed=seed, use_synthetic=use_synthetic)
                scores.append((result.testing.accuracy, result.testing.f1_macro, result.testing.samples))
            accuracy = np.array([s[0] for s in scores])
            f1 = np.array([s[1] for s in scores])
            summary[workout][mode] = {
                "test_accuracy_mean": round(float(accuracy.mean()), 4),
                "test_accuracy_min": round(float(accuracy.min()), 4),
                "test_f1_mean": round(float(f1.mean()), 4),
                "per_seed_accuracy": [round(float(a), 4) for a in accuracy],
                "test_samples": [s[2] for s in scores],
            }
            print(workout, mode, summary[workout][mode], flush=True)
    out = DATASETS / "evaluation.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
