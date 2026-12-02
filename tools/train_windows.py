"""Cross-validate (by whole video) and train a repetition-window model.

Usage: python tools/train_windows.py "Standing March"
       python tools/train_windows.py "Standing Side Crunches"
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workout_monitor.config import WORKOUT_CLASSES, ensure_runtime_directories, model_paths, slugify  # noqa: E402
from workout_monitor.features import FEATURE_NAMES  # noqa: E402
from workout_monitor.ml import WINDOW_WORKOUTS  # noqa: E402
from workout_monitor.synthetic import is_synthetic, parent_of  # noqa: E402

FOLDS = 5


def forest(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400, class_weight="balanced_subsample", max_features="sqrt",
        min_samples_leaf=2, n_jobs=-1, random_state=seed, oob_score=True,
    )


def load_samples(dataset: Path, vectorize) -> pd.DataFrame:
    frame = pd.read_csv(dataset)
    records = []
    columns = list(FEATURE_NAMES)
    for _, group in frame.groupby("rep_id", sort=False):
        group = group.sort_values("timestamp_ms")
        source = str(group["source_video"].iloc[0])
        records.append(
            {
                "label": group["label"].iloc[0],
                "video": parent_of(source),
                "synthetic": is_synthetic(source),
                "vector": vectorize(group[columns].to_numpy(np.float32), group["timestamp_ms"].to_numpy(float) / 1000.0),
            }
        )
    return pd.DataFrame(records)


def duplicate_aware_folds(samples: pd.DataFrame, folds: int) -> tuple[dict[str, int], int]:
    """Assign whole videos to folds, keeping near-identical recordings in the same fold.

    Recordings of the same session (or copies of one clip) are almost identical, so
    splitting them across folds lets the model "recognise" its test videos and
    inflates accuracy. Videos whose average repetition is nearly the same are grouped
    and never separated; folds are also balanced across the posture classes.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.model_selection import StratifiedGroupKFold

    real = samples.loc[~samples["synthetic"]]
    vectors = np.stack(real["vector"].to_numpy())
    means = pd.DataFrame(vectors).groupby(real["video"].to_numpy()).mean()
    label_of = real.groupby("video")["label"].first().reindex(means.index)
    standardized = ((means - means.mean()) / (means.std() + 1e-9)).to_numpy()
    cut = 0.2 * np.sqrt(2.0 * standardized.shape[1])  # 'nearly identical' relative to the feature count
    group_of = fcluster(linkage(standardized, method="average", metric="euclidean"), t=cut, criterion="distance")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    fold_of: dict[str, int] = {}
    for fold, (_, test) in enumerate(splitter.split(standardized, label_of.to_numpy(), groups=group_of)):
        for video in means.index[test]:
            fold_of[video] = fold
    return fold_of, int(len(set(group_of)))


def main(workout: str) -> None:
    if workout not in WINDOW_WORKOUTS:
        raise SystemExit(f"{workout!r} is not a repetition-window workout: {sorted(WINDOW_WORKOUTS)}")
    strategy, base_names, feature_names, vectorize = WINDOW_WORKOUTS[workout]
    dataset = ROOT / "datasets" / f"{slugify(workout)}.csv"
    samples = load_samples(dataset, vectorize)
    samples = samples[samples["label"].isin(WORKOUT_CLASSES[workout])].reset_index(drop=True)
    encoder = LabelEncoder().fit(samples["label"])
    classes = encoder.classes_.tolist()
    y = encoder.transform(samples["label"])
    X = np.stack(samples["vector"].to_numpy())
    synthetic = samples["synthetic"].to_numpy()

    real_videos = samples.loc[~samples["synthetic"]].groupby("label")["video"].unique()
    folds = max(2, min(FOLDS, int(min(len(videos) for videos in real_videos))))  # at most one fold per video of the smallest class
    fold_of, duplicate_groups = duplicate_aware_folds(samples, folds)
    fold = samples["video"].map(fold_of).to_numpy()
    print(f"{workout}: {len(samples)} samples ({int((~synthetic).sum())} real repetitions); "
          f"videos per class: { {k: len(v) for k, v in real_videos.items()} }; "
          f"near-duplicate recordings kept together: {duplicate_groups} groups")

    results: dict[str, dict] = {}
    for mode, use_synthetic in (("real_only", False), ("real+augmented", True)):
        truth: list[int] = []
        predicted: list[int] = []
        fold_accuracy: list[float] = []
        for held_out in range(folds):
            train = (fold != held_out) & (use_synthetic | ~synthetic)
            test = (fold == held_out) & ~synthetic
            model = forest().fit(X[train], y[train])
            prediction = model.predict(X[test])
            truth.extend(y[test]); predicted.extend(prediction)
            fold_accuracy.append(float(accuracy_score(y[test], prediction)))
        matrix = confusion_matrix(truth, predicted, labels=range(len(classes)))
        per_class = {c: round(float(matrix[i, i] / max(matrix[i].sum(), 1)), 4) for i, c in enumerate(classes)}
        precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="macro", zero_division=0)
        results[mode] = {
            "accuracy": round(float(accuracy_score(truth, predicted)), 4),
            "precision_macro": round(float(precision), 4),
            "recall_macro": round(float(recall), 4),
            "f1_macro": round(float(f1), 4),
            "fold_accuracy": [round(a, 4) for a in fold_accuracy],
            "per_class_accuracy": per_class,
            "confusion": matrix.tolist(),
            "repetitions_tested": len(truth),
        }
        print(f"\n[{mode}] accuracy={results[mode]['accuracy']}  folds={results[mode]['fold_accuracy']}")
        for name, value in per_class.items():
            print(f"   {name:45s} {value:.1%}")

    # Final model: every real video plus all augmented rows.
    model = forest().fit(X, y)
    ensure_runtime_directories()
    paths = model_paths(workout)
    joblib.dump(model, paths["model"])
    joblib.dump(encoder, paths["encoder"])
    final = results["real+augmented"]
    metadata = {
        "app_schema_version": 1, "workout": workout, "classes": classes,
        "feature_names": list(feature_names), "base_feature_names": list(base_names),
        "feature_strategy": strategy, "trained_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset), "random_seed": 42, "split_group": "source_video",
        "evaluation": f"{folds}-fold cross-validation over whole videos, near-duplicate recordings kept together "
                      "(final model trained on all videos)",
        "training_real_repetitions": int((~synthetic).sum()),
        "training_augmented_repetitions": int(synthetic.sum()),
        "oob_score": float(getattr(model, "oob_score_", 0.0)),
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # There is no separate validation/test split here: every real repetition is scored once,
    # by the fold model that never saw its video. Both keys hold that pooled cross-validation score.
    metrics = {"accuracy": final["accuracy"], "precision_macro": final["precision_macro"],
               "recall_macro": final["recall_macro"], "f1_macro": final["f1_macro"],
               "samples": final["repetitions_tested"], "source": "pooled cross-validation (real repetitions)"}
    paths["metrics"].write_text(json.dumps({"workout": workout, "validation": metrics, "testing": metrics,
                                            "cross_validation": results}, indent=2), encoding="utf-8")
    with paths["confusion_matrix"].open("w", newline="", encoding="utf-8") as handle:
        handle.write("actual\\predicted," + ",".join(classes) + "\n")
        for name, row in zip(classes, final["confusion"]):
            handle.write(name + "," + ",".join(map(str, row)) + "\n")
    print(f"\nSaved final model -> {paths['model']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Standing March")
