"""Remove corrupted rows from the labeled dataset CSVs, keeping every good line byte-for-byte.

A few rows in the datasets were damaged (text spliced into numbers, fields merged or
split, garbled labels or IDs), which makes pandas refuse to read the files. This tool
drops only those rows; it never rewrites or reformats a good row.

A row is dropped when:
  * it has the wrong number of fields;
  * its workout or label is not in the taxonomy (config.WORKOUT_CLASSES);
  * timestamp_ms, frame_index or any feature value is not a finite number;
  * its (workout, label, source_video) disagrees with the rest of its repetition;
  * its repetition has fewer than MIN_REP_ROWS rows left (an orphan, corrupted rep_id).

Usage:
    python tools/clean_datasets.py --check            # report only, change nothing
    python tools/clean_datasets.py                    # clean datasets/*.csv in place
    python tools/clean_datasets.py path/to/file.csv   # clean specific files

Back up the files first: cleaning replaces them in place.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workout_monitor.config import DATASETS_DIR, WORKOUT_CLASSES  # noqa: E402
from workout_monitor.dataset import DATASET_COLUMNS  # noqa: E402

MIN_REP_ROWS = 4  # the shortest window any workout model accepts


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _fields(line: str) -> list[str]:
    return line.rstrip("\r\n").split(",")


def _row_problem(parts: list[str], header: list[str], first_numeric: int) -> str | None:
    if len(parts) != len(header):
        return "wrong field count"
    workout, label = parts[0], parts[1]
    if workout not in WORKOUT_CLASSES:
        return "unknown workout"
    if label not in WORKOUT_CLASSES[workout]:
        return "unknown label"
    if not (_is_number(parts[4]) and _is_number(parts[5])):
        return "non-numeric frame_index/timestamp"
    if not all(_is_number(value) for value in parts[first_numeric:]):
        return "non-numeric feature value"
    return None


def clean(path: Path, write: bool) -> dict[str, int]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        header_line = handle.readline()
        header = _fields(header_line)
        if header != list(DATASET_COLUMNS):
            raise SystemExit(f"{path.name}: header does not match the dataset schema; not touching it.")
        first_numeric = header.index("created_utc") + 1

        # Pass 1: per repetition, which (workout, label, source_video) do its valid rows agree on?
        identity: dict[str, Counter] = defaultdict(Counter)
        total = 0
        for line in handle:
            total += 1
            parts = _fields(line)
            if _row_problem(parts, header, first_numeric) is None:
                identity[parts[2]][(parts[0], parts[1], parts[3])] += 1
    majority = {rep: counts.most_common(1)[0][0] for rep, counts in identity.items()}
    rep_rows = Counter()
    for rep, counts in identity.items():
        rep_rows[rep] = counts[majority[rep]]

    # Pass 2: keep every row that is valid, consistent and part of a real repetition.
    reasons: Counter = Counter()
    temp = path.with_name(path.name + ".cleaning")
    out = temp.open("w", encoding="utf-8", newline="") if write else None
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            if out:
                out.write(handle.readline())
            else:
                handle.readline()
            for line in handle:
                parts = _fields(line)
                problem = _row_problem(parts, header, first_numeric)
                if problem is None and (parts[0], parts[1], parts[3]) != majority[parts[2]]:
                    problem = "disagrees with its repetition"
                if problem is None and rep_rows[parts[2]] < MIN_REP_ROWS:
                    problem = "orphan repetition"
                if problem:
                    reasons[problem] += 1
                elif out:
                    out.write(line)
    finally:
        if out:
            out.close()
    if write:
        if reasons:
            os.replace(temp, path)
        else:
            temp.unlink()
    return {"rows": total, "dropped": sum(reasons.values()), **reasons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="CSV files (default: datasets/*.csv)")
    parser.add_argument("--check", action="store_true", help="report problems without changing files")
    args = parser.parse_args()
    files = args.files or sorted(DATASETS_DIR.glob("*.csv"))
    for path in files:
        result = clean(path, write=not args.check)
        detail = ", ".join(f"{k}={v}" for k, v in result.items() if k not in ("rows", "dropped"))
        action = "would drop" if args.check else "dropped"
        print(f"{path.name:28s} rows={result['rows']:7d}  {action} {result['dropped']:3d}  {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
