from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

if VENV_PYTHON.is_file() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() \
        and not os.environ.get("FORMGUARD_IN_VENV"):
    environment = {**os.environ, "FORMGUARD_IN_VENV": "1", "PYTHONWARNINGS": "ignore"}
    raise SystemExit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
                                     env=environment))

import argparse
import csv
import warnings

import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
warnings.filterwarnings("ignore")

from build_balanced_test import balanced_paths, balanced_samples, make_predict, test_units
from workout_monitor.config import WORKOUT_CLASSES, model_paths

LINE = 100


def saved_matrix(path: Path, labels: list[str]) -> list[list[int]] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    counts = {row[0]: dict(zip(rows[0][1:], map(int, row[1:]))) for row in rows[1:]}
    return [[counts.get(actual, {}).get(predicted, 0) for predicted in labels] for actual in labels]


def evaluate(workout: str, balanced: bool, seed: int = 42) -> tuple[str, bool]:
    labels = list(WORKOUT_CLASSES[workout])
    units = test_units(workout)
    predict = make_predict(workout)
    if balanced:
        samples, _ = balanced_samples(units, seed)
    else:
        samples = [(label, rows, times) for label, items in units.items() for rows, times in items]
    y_true = [label for label, _, _ in samples]
    y_pred = [predict(rows, times) for _, rows, times in samples]

    accuracy = accuracy_score(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)

    chart_path = balanced_paths(workout)[0] if balanced else model_paths(workout)["confusion_matrix"]
    chart = saved_matrix(chart_path, labels)
    matches = chart is not None and chart == matrix.tolist()

    unit = "frames" if workout == "Wall Sit" else "reps"
    width = max(len(label) for label in labels) + 2
    lines = [
        "",
        f"{workout.upper()}  ({len(y_true)} test {unit})",
        "-" * LINE,
        f"accuracy_score: {accuracy:.4f}  ({accuracy * 100:.2f}%)",
        "",
        "confusion_matrix (rows = real posture, columns = model's prediction):",
        f"{'':<{width}}" + "".join(f"{label[:12]:>14}" for label in labels),
        *(f"{label:<{width}}" + "".join(f"{value:>14}" for value in row) for label, row in zip(labels, matrix)),
        "",
        "classification_report:",
        report.rstrip(),
        "",
        "Same as the chart's confusion matrix: " + ("YES" if matches else "NO - check the chart files"),
    ]
    return "\n".join(lines), matches


def main() -> int:
    parser = argparse.ArgumentParser(description="Test-set metrics computed with scikit-learn.")
    parser.add_argument("--real", action="store_true", help="score the real test set instead of the balanced one")
    args = parser.parse_args()
    balanced = not args.real

    header = [
        "=" * LINE,
        "FORMGUARD AI - TEST METRICS COMPUTED WITH SCIKIT-LEARN " + sklearn.__version__
        + (" (balanced test set)" if balanced else " (real test set)"),
        "Functions: sklearn.metrics.accuracy_score, confusion_matrix, classification_report",
        "=" * LINE,
    ]
    print("\n".join(header), flush=True)
    output = list(header)
    all_match = True
    for workout in WORKOUT_CLASSES:
        text, matches = evaluate(workout, balanced)
        all_match &= matches
        print(text, flush=True)
        output.append(text)
    footer = [
        "",
        "=" * LINE,
        "precision = of the samples the model gave this posture, the share that really were it (column)",
        "recall    = of the samples that really were this posture, the share the model got right (row)",
        "f1-score  = the balance of precision and recall;  support = number of test samples of the posture",
        ("All six scikit-learn confusion matrices are identical to the charts."
         if all_match else "Some scikit-learn results differ from the charts - see the lines marked NO."),
        "=" * LINE,
    ]
    print("\n".join(footer))
    output.extend(footer)
    report_path = ROOT / "reports" / f"sklearn_metrics{'_balanced' if balanced else ''}.txt"
    report_path.write_text("\n".join(output) + "\n", encoding="utf-8")
    print(f"Saved: {report_path}")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
