"""Convert extracted video frames to frame-shape-independent features (no re-extraction).

Frames extracted before the portrait/landscape fix measured left-right distances in
units of the frame WIDTH and up-down distances in units of its HEIGHT. The stored
landmarks are hip-centred and torso-scaled, so the fix can be applied exactly: put x
and z into height units (multiply by width / height), rescale by the torso as before,
and recompute the distance features. Joint angles and torso lean come from MediaPipe's
3D world landmarks and do not change.

Each video's width / height is read from its first decoded frame. Converted rows are
marked "video-aspect" in created_utc, so running this twice changes nothing.

Usage:
    python tools/fix_aspect.py            # convert every extracted video
    python tools/fix_aspect.py --verify   # also re-extract 60 frames of a few videos and compare
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_videos import ASPECT_MARK, RAW_DIR  # noqa: E402
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.synthetic import _image_derived, _normalize, _split  # noqa: E402

FEATURES = list(FEATURE_NAMES)


def video_aspect(path: Path) -> float:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"could not decode {path}")
    return frame.shape[1] / frame.shape[0]


def square_features(matrix: np.ndarray, aspect: float) -> np.ndarray:
    """Exact conversion of stored features to the aspect-corrected schema."""
    points, angles, derived = _split(np.asarray(matrix, dtype=np.float64))
    points[..., 0] *= aspect
    points[..., 2] *= aspect
    points = _normalize(points)  # still hip-centred; rescaled by shoulder/hip width or torso
    _image_derived(points, derived)  # widths, tilts, knee heights, lateral and elbow distances
    return np.concatenate((points.reshape(len(points), -1), angles, derived), axis=1)


def convert_file(csv_path: Path, aspect: float) -> str:
    frame = pd.read_csv(csv_path, dtype={name: "float64" for name in FEATURES})
    if frame.empty:
        return "empty"
    if (frame["created_utc"] == ASPECT_MARK).all():
        return "already converted"
    frame[FEATURES] = square_features(frame[FEATURES].to_numpy(), aspect)
    frame["created_utc"] = ASPECT_MARK
    temp = csv_path.with_suffix(".converting")
    frame.to_csv(temp, index=False, float_format="%.6g")
    os.replace(temp, csv_path)
    return "converted"


def verify(items: list[dict], count: int = 3, frames: int = 60) -> None:
    """Re-extract the first frames of a few videos with the fixed code and compare."""
    import cv2

    from extract_videos import MAX_SIDE
    from workout_monitor.config import POSE_MODEL_PATH
    from workout_monitor.features import extract_feature_vector
    from workout_monitor.pose import PoseDetector

    worst = 0.0
    for item in items[:: max(1, len(items) // count)][:count]:
        stored = pd.read_csv(item["out"]).head(frames)
        capture = cv2.VideoCapture(item["path"])
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        fresh = {}
        with PoseDetector(POSE_MODEL_PATH) as detector:
            for index in range(int(stored["frame_index"].max()) + 1):
                ok, image = capture.read()
                if not ok:
                    break
                height, width = image.shape[:2]
                scale = MAX_SIDE / max(height, width)
                if scale < 1.0:
                    image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
                pose = detector.detect(image, int(round(index * 1000.0 / fps)))
                if pose.found:
                    fresh[index] = extract_feature_vector(pose.landmarks, pose.world_landmarks,
                                                          aspect=image.shape[1] / image.shape[0])
        capture.release()
        rows = [(fresh[i], stored.loc[stored["frame_index"] == i, FEATURES].to_numpy()[0])
                for i in stored["frame_index"] if i in fresh]
        diff = max(float(np.max(np.abs(a - b))) for a, b in rows)
        worst = max(worst, diff)
        print(f"  verify {Path(item['path']).name}: {len(rows)} frames, largest feature difference {diff:.2e}")
    print(f"  verify: largest difference over all checked frames {worst:.2e} (CSV stores 6 significant digits)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    items = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    aspects: dict[float, int] = {}
    for number, item in enumerate(items, start=1):
        csv_path = Path(item["out"])
        if not csv_path.is_file():
            counts["missing"] = counts.get("missing", 0) + 1
            continue
        aspect = video_aspect(Path(item["path"]))
        aspects[round(aspect, 3)] = aspects.get(round(aspect, 3), 0) + 1
        status = convert_file(csv_path, aspect)
        counts[status] = counts.get(status, 0) + 1
        if number % 50 == 0:
            print(f"  {number}/{len(items)} videos ...", flush=True)
    print(f"Done: {counts}; frame width/height values: {aspects}")
    if args.verify:
        verify(items)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
