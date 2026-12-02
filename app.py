from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from workout_monitor.config import POSE_MODEL_PATH, WORKOUT_CLASSES, ensure_runtime_directories


def environment_check() -> int:
    dependencies = {
        "mediapipe": "MediaPipe Pose Landmarker",
        "cv2": "OpenCV camera/video support",
        "numpy": "numerical feature extraction",
        "pandas": "dataset loading",
        "sklearn": "Random Forest training",
        "joblib": "model persistence",
        "PIL": "GUI video rendering",
    }
    missing: list[str] = []
    print(f"Python {sys.version.split()[0]}")
    for module, purpose in dependencies.items():
        available = importlib.util.find_spec(module) is not None
        print(f"[{'OK' if available else 'MISSING'}] {module}: {purpose}")
        if not available:
            missing.append(module)
    print(f"[{'OK' if POSE_MODEL_PATH.is_file() else 'MISSING'}] pose model: {POSE_MODEL_PATH}")
    if not POSE_MODEL_PATH.is_file():
        missing.append("pose_landmarker_lite.task")
    if missing:
        print("\nRun: python bootstrap.py")
        return 2
    print("\nEnvironment is ready.")
    return 0


def train_from_cli(dataset: Path, workout: str | None) -> int:
    from workout_monitor.ml import train_all_workouts, train_workout

    if workout:
        results = [train_workout(dataset, workout)]
    else:
        results = train_all_workouts(
            dataset, lambda name, index, total: print(f"Training {name} ({index}/{total})...")
        )
    for result in results:
        print(
            f"{result.workout}: validation accuracy={result.validation.accuracy:.3f}, "
            f"test accuracy={result.testing.accuracy:.3f}, test F1={result.testing.f1_macro:.3f}"
        )
        print(f"  model: {result.model_path}")
        print(f"  confusion matrix: {result.confusion_matrix_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline AI workout monitoring system")
    parser.add_argument("--check", action="store_true", help="check dependencies and offline assets")
    parser.add_argument("--train", type=Path, metavar="CSV", help="train models from a labeled CSV")
    parser.add_argument("--workout", choices=tuple(WORKOUT_CLASSES), help="train only one workout")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ensure_runtime_directories()
    if args.check:
        return environment_check()
    if args.train:
        return train_from_cli(args.train, args.workout)
    from workout_monitor.gui import launch

    launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
