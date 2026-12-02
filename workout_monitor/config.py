"""Application configuration and the authoritative workout taxonomy."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path


APP_NAME = "FormGuard AI"
APP_VERSION = "1.0.0"

# In a packaged (PyInstaller) app the bundled models, icons and pose model live in the
# bundle directory (sys._MEIPASS); from source they live in the project folder.
PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", None) or Path(__file__).resolve().parents[1])
POSE_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
# FORMGUARD_MODELS_DIR lets a run train/load models elsewhere without touching
# the existing ``trained_models`` folder.
TRAINED_MODELS_DIR = Path(os.environ.get("FORMGUARD_MODELS_DIR") or PROJECT_ROOT / "trained_models")
DATASETS_DIR = PROJECT_ROOT / "datasets"
SESSIONS_DIR = PROJECT_ROOT / "sessions"


WORKOUT_CLASSES: dict[str, tuple[str, ...]] = {
    "Squat": (
        "Good",
        "Too Low",
        "Too High",
        "Leaned Forward",
    ),
    "Wall Sit": (
        "Good",
        "Back Too Far",
        "Hips Too Low",
        "Hips Too High",
    ),
    "Standing March": (
        "Good",
        "Knees Too Low",
        "Arms Not Moving",
        "Arms Moving on the Same Side as the Leg",
    ),
    "Standing Side Crunches": (
        "Good",
        "Knees Too Low",
        "Elbow Too Far",
    ),
    "Standing Leg Raises": (
        "Good",
        "Too Low",
        "Excessive Torso Lean",
    ),
    "Static Lunges": (
        "Good",
        "Too high",
        "Torso not Forward",
    ),
}


WORKOUT_HINTS: dict[str, str] = {
    "Squat": "Stand sideways to the camera, upright with hands clasped at chest height, full body visible.",
    "Wall Sit": "Use a side view so the hips, knees, ankles, and back are visible.",
    "Standing March": "Face the camera, upright with arms at your sides, and keep hands, hips, knees, and feet in frame.",
    "Standing Side Crunches": "Face the camera, feet together, hands behind your head with elbows out wide and space above them.",
    "Standing Leg Raises": "Face the camera, feet together, hands clasped at chest height, both feet visible throughout.",
    "Static Lunges": "Stand sideways to the camera in a split stance, hands clasped at chest height, both legs and torso visible.",
}


def slugify(value: str) -> str:
    """Convert a display name to a stable file-system identifier."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def ensure_runtime_directories() -> None:
    """Create only the runtime folders the application actually uses."""
    for directory in (TRAINED_MODELS_DIR, DATASETS_DIR, SESSIONS_DIR, POSE_MODEL_PATH.parent):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            # A read-only install (for example under Program Files) can still run:
            # live monitoring only reads models, it never needs to create these.
            pass


def model_paths(workout: str) -> dict[str, Path]:
    base = slugify(workout)
    return {
        "model": TRAINED_MODELS_DIR / f"{base}_random_forest.joblib",
        "encoder": TRAINED_MODELS_DIR / f"{base}_label_encoder.joblib",
        "metadata": TRAINED_MODELS_DIR / f"{base}_metadata.json",
        "metrics": TRAINED_MODELS_DIR / f"{base}_metrics.json",
        "confusion_matrix": TRAINED_MODELS_DIR / f"{base}_confusion_matrix.csv",
    }

