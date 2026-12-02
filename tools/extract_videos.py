"""Extract per-frame pose features from the labelled video dataset.

Expected layout (folder names are matched to the taxonomy, ignoring case,
underscores and a few known spellings):

    video dataset/<workout>/<posture>/<video>.mp4

Every frame of every video goes through the MediaPipe Pose Landmarker (VIDEO mode,
the same detector the live app uses). One CSV per video is written to
``datasets/raw/<workout>/<posture>/<video>.csv`` with the standard dataset schema;
the whole video is one group (``rep_id`` = the video id) and is cut into
repetitions later by ``tools/build_video_dataset.py``.

The job is resumable: videos whose CSV already exists are skipped.

Usage:
    python tools/extract_videos.py                      # all videos, 4 worker processes
    python tools/extract_videos.py --workers 2
    python tools/extract_videos.py --limit 1            # quick timing test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workout_monitor.config import DATASETS_DIR, POSE_MODEL_PATH, WORKOUT_CLASSES, slugify  # noqa: E402
from workout_monitor.dataset import DATASET_COLUMNS  # noqa: E402

VIDEO_ROOT = ROOT / "video dataset"
RAW_DIR = DATASETS_DIR / "raw"
MAX_SIDE = 960  # frames are downscaled to this before pose detection (the model runs at 256 px)
# Written in the created_utc column: these rows' features account for the frame's shape
# (features.normalize_landmarks ``aspect``). Rows marked "video" are from before that fix.
ASPECT_MARK = "video-aspect"

# Folder spellings that differ from the taxonomy.
POSTURE_ALIASES = {
    "exessive torso lean": "Excessive Torso Lean",
    "arms moving same side as leg": "Arms Moving on the Same Side as the Leg",
}


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def resolve(workout_folder: str, posture_folder: str) -> tuple[str, str]:
    workouts = {_key(name): name for name in WORKOUT_CLASSES}
    workout = workouts.get(_key(workout_folder))
    if workout is None:
        raise ValueError(f"Unknown workout folder: {workout_folder!r}")
    postures = {_key(name): name for name in WORKOUT_CLASSES[workout]}
    postures.update({_key(alias): name for alias, name in POSTURE_ALIASES.items()
                     if name in WORKOUT_CLASSES[workout]})
    posture = postures.get(_key(posture_folder))
    if posture is None:
        raise ValueError(f"Unknown posture folder for {workout}: {posture_folder!r}")
    return workout, posture


def video_id(posture: str, path: Path) -> str:
    """Unique, '|'-free id: the same file name can appear in different posture folders."""
    return f"{slugify(posture)}__{path.name.replace('|', '_')}"


def file_fingerprint(path: Path) -> str:
    """Size plus a hash of the first and last MiB: enough to spot copied videos."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    digest.update(str(size).encode())
    with path.open("rb") as handle:
        digest.update(handle.read(1 << 20))
        if size > (2 << 20):
            handle.seek(-(1 << 20), os.SEEK_END)
            digest.update(handle.read(1 << 20))
    return digest.hexdigest()


def list_videos() -> list[dict]:
    items = []
    for path in sorted(VIDEO_ROOT.glob("*/*/*")):
        if path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".m4v"}:
            continue
        workout, posture = resolve(path.parent.parent.name, path.parent.name)
        out = RAW_DIR / slugify(workout) / slugify(posture) / f"{path.stem}.csv"
        items.append({"path": str(path), "workout": workout, "posture": posture,
                      "video_id": video_id(posture, path), "out": str(out)})
    return items


def extract_one(item: dict) -> dict:
    """Run pose detection on every frame of one video and write its CSV (worker process)."""
    import cv2

    from workout_monitor.features import FEATURE_NAMES, extract_feature_map
    from workout_monitor.pose import PoseDetector

    started = time.monotonic()
    path, out = Path(item["path"]), Path(item["out"])
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {**item, "error": "could not open video"}
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps if 1.0 < fps < 240.0 else 30.0
    frames = pose_frames = 0
    temp = out.with_suffix(".partial")
    temp.parent.mkdir(parents=True, exist_ok=True)
    try:
        with PoseDetector(POSE_MODEL_PATH) as detector, temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(DATASET_COLUMNS)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                index = frames
                frames += 1
                height, width = frame.shape[:2]
                scale = MAX_SIDE / max(height, width)
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
                timestamp_ms = int(round(index * 1000.0 / fps))
                pose = detector.detect(frame, timestamp_ms)
                if not pose.found:
                    continue
                pose_frames += 1
                features = extract_feature_map(
                    pose.landmarks or (), pose.world_landmarks, aspect=frame.shape[1] / max(frame.shape[0], 1)
                )
                writer.writerow(
                    [item["workout"], item["posture"], item["video_id"], item["video_id"], index, timestamp_ms,
                     ASPECT_MARK]
                    + [f"{features[name]:.6g}" for name in FEATURE_NAMES]
                )
    except Exception as exc:  # keep the batch going; the video is reported and retried next run
        temp.unlink(missing_ok=True)
        return {**item, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        capture.release()
    os.replace(temp, out)
    return {**item, "frames": frames, "pose_frames": pose_frames, "fps": fps,
            "seconds": round(time.monotonic() - started, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="only process this many videos (testing)")
    args = parser.parse_args()

    items = list_videos()
    # Duplicate files: the same recording in two posture folders contradicts itself, and
    # two copies in one folder would leak across train/test splits. Keep only clean ones.
    by_print: dict[str, list[dict]] = {}
    for item in items:
        by_print.setdefault(file_fingerprint(Path(item["path"])), []).append(item)
    duplicates = []
    keep = []
    for group in by_print.values():
        postures = {item["posture"] for item in group}
        if len(group) == 1:
            keep.append(group[0])
        elif len(postures) == 1:
            keep.append(group[0])
            duplicates += [{"video": item["path"], "reason": "duplicate copy"} for item in group[1:]]
        else:
            duplicates += [{"video": item["path"], "reason": "same video in different postures"} for item in group]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "duplicates.json").write_text(json.dumps(duplicates, indent=2), encoding="utf-8")
    manifest = [{k: item[k] for k in ("path", "workout", "posture", "video_id", "out")} for item in keep]
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    todo = [item for item in keep if not Path(item["out"]).is_file()]
    already = len(keep) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(items)} videos found, {len(duplicates)} duplicate(s) excluded, "
          f"{already} already extracted, {len(todo)} to process.", flush=True)

    log_path = RAW_DIR / "extraction_log.jsonl"
    started = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool, log_path.open("a", encoding="utf-8") as log:
        futures = [pool.submit(extract_one, item) for item in todo]
        for future in as_completed(futures):
            result = future.result()
            done += 1
            log.write(json.dumps(result) + "\n")
            log.flush()
            elapsed = time.monotonic() - started
            eta = elapsed / done * (len(todo) - done)
            status = result.get("error") or (f"{result['pose_frames']}/{result['frames']} frames with pose "
                                             f"in {result['seconds']}s")
            print(f"[{done}/{len(todo)}] {result['workout']} / {result['posture']} / "
                  f"{Path(result['path']).name}: {status}  (ETA {eta / 60:.0f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
