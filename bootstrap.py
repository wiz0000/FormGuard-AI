from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

from workout_monitor.config import POSE_MODEL_PATH, PROJECT_ROOT, ensure_runtime_directories


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"


def install_dependencies() -> None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--upgrade", "-r", str(PROJECT_ROOT / "requirements.txt")]
    )


def download_pose_model(force: bool = False) -> None:
    if POSE_MODEL_PATH.is_file() and not force:
        existing_digest = hashlib.sha256(POSE_MODEL_PATH.read_bytes()).hexdigest()
        if existing_digest == MODEL_SHA256:
            print(f"Pose model already present and verified: {POSE_MODEL_PATH}")
            return
        print("The existing pose model did not pass checksum verification; downloading a clean copy.")
    POSE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the official MediaPipe Pose Landmarker Lite model...")
    candidate = POSE_MODEL_PATH.with_suffix(".task.download")
    try:
        urllib.request.urlretrieve(MODEL_URL, candidate)
        if candidate.stat().st_size < 1_000_000:
            raise RuntimeError("The downloaded pose model is unexpectedly small.")
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError(
                "The pose model checksum did not match the expected official asset. "
                "Delete the partial download and try again."
            )
        candidate.replace(POSE_MODEL_PATH)
    finally:
        candidate.unlink(missing_ok=True)
    print(f"Pose model saved ({POSE_MODEL_PATH.stat().st_size / 1_000_000:.1f} MB, SHA256 {digest[:12]}...).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up FormGuard AI")
    parser.add_argument("--skip-dependencies", action="store_true", help="download only the pose model")
    parser.add_argument("--force-model", action="store_true", help="replace the existing pose model")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or newer is required. Python 3.12 is recommended.")
    ensure_runtime_directories()
    if not args.skip_dependencies:
        install_dependencies()
    download_pose_model(args.force_model)
    print("\nSetup complete. Start the application with: python app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
