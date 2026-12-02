from __future__ import annotations

import argparse
import textwrap

from posture_accuracy import (
    REPORTS_DIR,
    WorkoutResult,
    _style,
    load_result,
    save_overview_chart,
)
from workout_monitor.config import WORKOUT_CLASSES

LINE = 100
CELL = 15


def _short(label: str) -> str:
    return textwrap.shorten(label, CELL - 1, placeholder="..")


def draw_matrix(result: WorkoutResult, balanced: bool):
    import matplotlib.pyplot as plt

    from posture_accuracy import INK, INK_SECONDARY, _colormap, _heatmap

    n = len(result.labels)
    figure, ax = plt.subplots(figsize=(10.5, 8.5), layout="constrained")
    _heatmap(ax, result, _colormap())
    for text in ax.texts:
        text.set_fontsize(17 if n <= 3 else 15)
    wrap = 14 if n > 3 else 18
    ax.set_xticks(range(n), ["\n".join(textwrap.wrap(label, wrap)) for label in result.labels], fontsize=11)
    ax.tick_params(axis="y", labelsize=11, pad=8)
    ax.tick_params(axis="x", pad=8)
    ax.set_xlabel("Predicted posture", fontsize=12, labelpad=14, color=INK_SECONDARY)
    ax.set_ylabel("Actual posture (total in brackets)", fontsize=12, labelpad=14, color=INK_SECONDARY)
    figure.suptitle(f"{result.workout}: accuracy {result.accuracy * 100:.2f}%",
                    fontsize=19, fontweight="bold", color=INK)
    return figure


def print_matrix(result: WorkoutResult) -> None:
    n = len(result.labels)
    name_width = max(len("Actual / Predicted"), *(len(label) for label in result.labels)) + 2
    print()
    print(f"{result.workout.upper()}  ({result.evaluation}, {result.total} test {result.unit})")
    print("-" * LINE)
    header = f"{'Actual / Predicted':<{name_width}}" + "".join(f"{_short(p):>{CELL}}" for p in result.labels)
    print(header + f"{'Total':>9}{'Correct':>10}")
    for i, label in enumerate(result.labels):
        cells = "".join(
            f"{('[' + str(count) + ']') if i == j else str(count):>{CELL}}"
            for j, count in enumerate(result.matrix[i])
        )
        recall = result.recall(i)
        correct = "N/A" if recall is None else f"{recall * 100:.1f}%"
        print(f"{label:<{name_width}}{cells}{sum(result.matrix[i]):>9}{correct:>10}")
    totals = "".join(f"{sum(row[j] for row in result.matrix):>{CELL}}" for j in range(n))
    print(f"{'Predicted total':<{name_width}}{totals}{result.total:>9}{result.accuracy * 100:>9.1f}%")
    long_names = [label for label in result.labels if _short(label) != label]
    if long_names:
        print("  " + "; ".join(f"{_short(label)} = {label}" for label in long_names))
    if result.split_notes:
        print("  Samples per posture: " + "; ".join(f"{label} {note}" for label, note in zip(result.labels, result.split_notes)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Confusion matrices for every FormGuard AI workout.")
    parser.add_argument("--workout", choices=tuple(WORKOUT_CLASSES), help="show only this workout, in detail")
    parser.add_argument("--no-show", action="store_true", help="print and save the charts; open no window")
    parser.add_argument("--real", action="store_true",
                        help="show the real test set as it is (unequal postures) instead of the balanced one")
    parser.add_argument("--balanced", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    workouts_to_check = [args.workout] if args.workout else list(WORKOUT_CLASSES)
    args.balanced = not args.real and all(load_result(w, balanced=True) is not None for w in workouts_to_check)
    if not args.real and not args.balanced:
        print("No balanced test set found (run: python tools/build_balanced_test.py); showing the real test set.")
    suffix = "_balanced" if args.balanced else ""

    print("=" * LINE)
    print("FORMGUARD AI - CONFUSION MATRICES (rows = real posture, columns = model's prediction)"
          + (" - BALANCED TEST SET" if args.balanced else ""))
    print("=" * LINE)

    workouts = [args.workout] if args.workout else list(WORKOUT_CLASSES)
    results: list[WorkoutResult] = []
    for workout in workouts:
        result = load_result(workout, balanced=args.balanced)
        if result is None:
            hint = "Run tools/build_balanced_test.py first." if args.balanced else "Train this workout first."
            print(f"\n{workout.upper()}\n" + "-" * LINE + f"\nNo confusion matrix found. {hint}")
            continue
        print_matrix(result)
        results.append(result)
    print()
    print("=" * LINE)
    print("[n] = correct predictions (the diagonal). Every other number is a mistake: the real posture")
    print("is its row, and the model's prediction is its column. Correct = diagonal / row total.")
    print("=" * LINE)
    if not results:
        return 1

    try:
        import matplotlib

        if args.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, so no charts were drawn: python -m pip install matplotlib")
        return 0
    _style(plt)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    saved = []
    for result in results:
        path = REPORTS_DIR / f"{result.workout.lower().replace(' ', '_')}_confusion_matrix{suffix}.png"
        figure = draw_matrix(result, args.balanced)
        figure.savefig(path, dpi=200)
        plt.close(figure)
        saved.append(path)
    if not args.workout:
        overview = REPORTS_DIR / f"all_workouts_confusion{suffix}.png"
        plt.close(save_overview_chart(results, overview, balanced=args.balanced))
        saved.append(overview)
    print("Saved: " + ", ".join(path.name for path in saved) + f"  (in {REPORTS_DIR})")

    if args.no_show or matplotlib.get_backend().lower() == "agg":
        plt.close("all")
        return 0
    print(f"Showing {len(results)} chart(s) one at a time - close each window to see the next.")
    for number, result in enumerate(results, start=1):
        figure = draw_matrix(result, args.balanced)
        figure.set_size_inches(10.5, 8.5)
        figure.canvas.manager.set_window_title(
            f"{number} of {len(results)}: {result.workout} - confusion matrix (close to see the next)"
        )
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
