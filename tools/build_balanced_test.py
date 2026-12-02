"""Build a BALANCED test confusion matrix: the same number of test samples per posture.

The real test set (the ~15% of videos held out by ``ml.train_workout``) has unequal
postures, for example Squat 45 / 60 / 53 / 46 reps. This tool makes every posture the
same size, target = total test samples / number of postures (Squat: 204 / 4 = 51):

  * a posture with MORE real test samples than the target: the target number is drawn
    from its real test samples at random, without repeats;
  * a posture with FEWER: all its real test samples are kept, and the rest are synthetic
    copies (synthetic.augment_sequence: small changes of body proportions, camera angle
    and landmark noise) made ONLY from that posture's own real TEST samples, never from
    training data.

Every sample, real or synthetic, goes through the trained model, and the model's actual
answer is what is counted. No cell of the matrix is set by hand.

Outputs, next to the real ones (which are not changed):
    trained_models/<workout>_confusion_matrix_balanced.csv
    trained_models/<workout>_balanced_test.json   (real / synthetic count per posture)

The balanced matrix is a supplementary view. Synthetic copies are not new recordings,
so the real test-set matrix remains the primary result; always report both, and say
how many samples in each posture are synthetic.

Usage: python tools/build_balanced_test.py [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workout_monitor.config import DATASETS_DIR, TRAINED_MODELS_DIR, WORKOUT_CLASSES, model_paths, slugify  # noqa: E402
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.ml import WINDOW_WORKOUTS, WorkoutPredictor, _split_group_ids  # noqa: E402
from workout_monitor.synthetic import SYNTHETIC_PREFIX, augment_sequence, face_right  # noqa: E402

FEATURES = list(FEATURE_NAMES)


def balanced_paths(workout: str) -> tuple[Path, Path]:
    base = slugify(workout)
    return (TRAINED_MODELS_DIR / f"{base}_confusion_matrix_balanced.csv",
            TRAINED_MODELS_DIR / f"{base}_balanced_test.json")


def test_units(workout: str) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Real test samples per posture: (feature rows, timestamps in s). Wall Sit: one frame each."""
    frame = pd.read_csv(DATASETS_DIR / f"{slugify(workout)}.csv", low_memory=False)
    real = frame[~frame["source_video"].astype(str).str.startswith(SYNTHETIC_PREFIX)]
    real = real[real["label"].isin(WORKOUT_CLASSES[workout])]
    groups = real[["source_video", "label"]].drop_duplicates()
    _, _, test_videos = _split_group_ids(groups.itertuples(index=False, name=None), 42)
    test = real[real["source_video"].isin(test_videos)]
    units: dict[str, list] = {label: [] for label in WORKOUT_CLASSES[workout]}
    for _, rep in test.groupby("rep_id", sort=True):
        rep = rep.sort_values("timestamp_ms")
        rows = rep[FEATURES].to_numpy(np.float64)
        times = rep["timestamp_ms"].to_numpy(float) / 1000.0
        label = str(rep["label"].iloc[0])
        if workout == "Wall Sit":  # the Wall Sit model judges single frames
            units[label].extend((rows[i : i + 1], times[i : i + 1]) for i in range(len(rows)))
        else:
            units[label].append((rows, times))
    return units


def make_predict(workout: str):
    predictor = WorkoutPredictor(workout)
    if workout == "Squat":
        return lambda rows, times: predictor.predict_repetition(rows)[0]
    if workout in WINDOW_WORKOUTS:
        return lambda rows, times: predictor.predict_window(rows, times)[0]
    indexes = predictor._feature_indexes  # Wall Sit: a single frame, no smoothing, as in training

    def predict_frame(rows, times):
        matrix = rows.astype(np.float32)
        if predictor.facing_normalized:
            matrix = face_right(matrix, per_frame=True)[0]
        index = int(np.argmax(predictor.model.predict_proba(matrix[:, indexes])[0]))
        return str(predictor.encoder.inverse_transform([index])[0])

    return predict_frame


def balanced_samples(units: dict[str, list], seed: int) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], dict]:
    """The balanced test set: (true label, rows, timestamps) per sample, and the real/synthetic count."""
    rng = np.random.default_rng(seed)
    labels = sorted(units)
    target = int(round(sum(len(v) for v in units.values()) / len(labels)))
    samples: list[tuple[str, np.ndarray, np.ndarray]] = []
    composition = {}
    for label in labels:
        items = units[label]
        if len(items) >= target:
            chosen = [items[i] for i in rng.choice(len(items), size=target, replace=False)]
            synthetic = []
        else:
            chosen = list(items)
            order = rng.permutation(len(items))
            synthetic = []
            for number in range(target - len(items)):
                rows, times = items[order[number % len(items)]]
                synthetic.append((augment_sequence(rows, rng).astype(np.float64), times))
        samples.extend((label, rows, times) for rows, times in chosen + synthetic)
        composition[label] = {"real": len(chosen), "synthetic": len(synthetic), "real_available": len(items)}
    return samples, composition


def write_matrix(path: Path, labels: list[str], counts: dict[tuple[str, str], int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *labels])
        for actual in labels:
            writer.writerow([actual, *(counts.get((actual, predicted), 0) for predicted in labels)])


def build(workout: str, seed: int) -> dict:
    units = test_units(workout)
    predict = make_predict(workout)
    labels = sorted(units)
    total = sum(len(v) for v in units.values())
    target = int(round(total / len(labels)))

    # Check first: the real test samples must reproduce the saved (real) confusion matrix.
    real_counts: dict[tuple[str, str], int] = {}
    for label, items in units.items():
        for rows, times in items:
            key = (label, predict(rows, times))
            real_counts[key] = real_counts.get(key, 0) + 1
    with model_paths(workout)["confusion_matrix"].open(encoding="utf-8") as handle:
        saved = list(csv.reader(handle))
    saved_counts = {(row[0], name): int(value) for row in saved[1:] for name, value in zip(saved[0][1:], row[1:])}
    reproduces = all(saved_counts.get(key, 0) == count for key, count in real_counts.items()) and \
        sum(saved_counts.values()) == sum(real_counts.values())

    counts: dict[tuple[str, str], int] = {}
    samples, composition = balanced_samples(units, seed)
    for label, rows, times in samples:
        key = (label, predict(rows, times))
        counts[key] = counts.get(key, 0) + 1

    matrix_path, info_path = balanced_paths(workout)
    write_matrix(matrix_path, labels, counts)
    info = {
        "workout": workout,
        "unit": "frames" if workout == "Wall Sit" else "reps",
        "target_per_posture": target,
        "real_test_total": total,
        "postures": composition,
        "seed": seed,
        "method": "postures above the target: random real test samples without repeats; below: all real "
                  "test samples plus synthetic copies of that posture's own real test samples "
                  "(synthetic.augment_sequence). Every sample is classified by the trained model.",
        "real_matrix_reproduced": reproduces,
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for workout in WORKOUT_CLASSES:
        info = build(workout, args.seed)
        parts = ", ".join(f"{label} {c['real']} real + {c['synthetic']} synthetic"
                          for label, c in info["postures"].items())
        check = "OK" if info["real_matrix_reproduced"] else "MISMATCH with the saved real matrix"
        print(f"{workout}: {info['target_per_posture']} {info['unit']} per posture ({parts}); real check {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
