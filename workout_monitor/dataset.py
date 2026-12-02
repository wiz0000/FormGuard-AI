"""Append-only CSV storage for manually delimited, labeled repetitions."""

from __future__ import annotations

import csv
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .features import FEATURE_NAMES


METADATA_COLUMNS: tuple[str, ...] = (
    "workout",
    "label",
    "rep_id",
    "source_video",
    "frame_index",
    "timestamp_ms",
    "created_utc",
)
DATASET_COLUMNS: tuple[str, ...] = METADATA_COLUMNS + FEATURE_NAMES


@dataclass(frozen=True, slots=True)
class LabeledFrame:
    frame_index: int
    timestamp_ms: int
    features: Sequence[float]


class DatasetWriter:
    """Writes complete repetitions atomically under a process-local lock."""

    _lock = threading.Lock()

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)

    def append_repetition(
        self,
        workout: str,
        label: str,
        source_video: str,
        frames: Sequence[LabeledFrame],
    ) -> tuple[str, int]:
        if not frames:
            raise ValueError("No valid pose frames were captured for this repetition.")
        wrong_width = [frame.frame_index for frame in frames if len(frame.features) != len(FEATURE_NAMES)]
        if wrong_width:
            raise ValueError(f"Feature width mismatch in frames: {wrong_width[:5]}")

        rep_id = uuid.uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=DATASET_COLUMNS)
                if needs_header:
                    writer.writeheader()
                for frame in frames:
                    row = {
                        "workout": workout,
                        "label": label,
                        "rep_id": rep_id,
                        "source_video": source_video,
                        "frame_index": frame.frame_index,
                        "timestamp_ms": frame.timestamp_ms,
                        "created_utc": created,
                    }
                    row.update(dict(zip(FEATURE_NAMES, (float(value) for value in frame.features))))
                    writer.writerow(row)
        return rep_id, len(frames)

