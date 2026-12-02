"""Random Forest training, evaluation, persistence, and stable inference."""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .config import WORKOUT_CLASSES, ensure_runtime_directories, model_paths
from .dataset import METADATA_COLUMNS
from .features import FEATURE_NAMES, SQUAT_MODEL_FEATURE_NAMES
from . import crunch, leg_raise, lunge, march
from .synthetic import SYNTHETIC_PREFIX, face_right

# Side-view workouts judged by ml.py itself: their rows are mirrored so the person
# faces image-right before the model sees them (see synthetic.face_right).
FACING_NORMALIZED_WORKOUTS = frozenset({"Squat", "Wall Sit"})
_FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}


def _squat_repetition_vector(rows: Sequence[Sequence[float]], indexes: np.ndarray, normalize: bool) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float32)
    if normalize:
        matrix, _ = face_right(matrix)
    return aggregate_repetition_features(matrix[:, indexes])

# Workouts judged one repetition at a time from a short window of frames:
# workout -> (strategy, base feature names, saved feature names, window vectorizer).
WINDOW_WORKOUTS = {
    "Standing March": (
        "march_window", march.MARCH_BASE_FEATURE_NAMES, march.MARCH_FEATURE_NAMES, march.window_vector,
    ),
    "Standing Side Crunches": (
        "crunch_window", crunch.CRUNCH_BASE_FEATURE_NAMES, crunch.CRUNCH_FEATURE_NAMES, crunch.window_vector,
    ),
    "Static Lunges": (
        "lunge_window", lunge.LUNGE_BASE_FEATURE_NAMES, lunge.LUNGE_FEATURE_NAMES, lunge.window_vector,
    ),
    "Standing Leg Raises": (
        "leg_raise_window",
        leg_raise.LEG_RAISE_BASE_FEATURE_NAMES,
        leg_raise.LEG_RAISE_FEATURE_NAMES,
        leg_raise.window_vector,
    ),
}
_WINDOW_STRATEGIES = {strategy: spec for strategy, *spec in WINDOW_WORKOUTS.values()}


REPETITION_AGGREGATIONS = ("mean", "std", "min", "max")


def repetition_feature_names(base_feature_names: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        f"{statistic}__{name}"
        for statistic in REPETITION_AGGREGATIONS
        for name in base_feature_names
    )


def aggregate_repetition_features(feature_rows: Sequence[Sequence[float]]) -> np.ndarray:
    """Summarize a short movement window into one stable repetition sample."""
    matrix = np.asarray(feature_rows, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("At least one two-dimensional feature row is required.")
    return np.concatenate(
        (
            np.mean(matrix, axis=0),
            np.std(matrix, axis=0),
            np.min(matrix, axis=0),
            np.max(matrix, axis=0),
        )
    ).astype(np.float32, copy=False)


class DatasetError(ValueError):
    pass


class ModelNotReadyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    samples: int


@dataclass(frozen=True, slots=True)
class TrainingResult:
    workout: str
    classes: tuple[str, ...]
    training_samples: int
    validation: EvaluationMetrics
    testing: EvaluationMetrics
    model_path: str
    encoder_path: str
    confusion_matrix_path: str


class PredictionSmoother:
    """Probability averaging plus label hysteresis to prevent visual flicker."""

    def __init__(self, window_size: int = 12, switch_votes: int = 7, minimum_confidence: float = 0.45) -> None:
        if switch_votes > window_size:
            raise ValueError("switch_votes cannot exceed window_size")
        self.window_size = window_size
        self.switch_votes = switch_votes
        self.minimum_confidence = minimum_confidence
        self._history: deque[np.ndarray] = deque(maxlen=window_size)
        self._stable_index: int | None = None

    def update(self, probabilities: Sequence[float]) -> tuple[int, float]:
        vector = np.asarray(probabilities, dtype=float)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("A one-dimensional probability vector is required.")
        total = float(vector.sum())
        if total <= 0:
            vector = np.full(vector.shape, 1.0 / vector.size)
        else:
            vector = vector / total
        self._history.append(vector)
        average = np.mean(np.stack(tuple(self._history)), axis=0)
        candidate = int(np.argmax(average))
        candidate_confidence = float(average[candidate])

        if self._stable_index is None:
            self._stable_index = candidate
        elif candidate != self._stable_index and candidate_confidence >= self.minimum_confidence:
            recent_votes = [int(np.argmax(item)) for item in self._history]
            if recent_votes.count(candidate) >= min(self.switch_votes, len(recent_votes)):
                self._stable_index = candidate

        stable = int(self._stable_index)
        return stable, float(average[stable])

    def reset(self) -> None:
        self._history.clear()
        self._stable_index = None


class ModelRepository:
    def model_exists(self, workout: str) -> bool:
        paths = model_paths(workout)
        return paths["model"].is_file() and paths["encoder"].is_file() and paths["metadata"].is_file()

    def load(self, workout: str) -> tuple[object, object, dict[str, object]]:
        try:
            import joblib
        except ImportError as exc:
            raise ModelNotReadyError("joblib is not installed.") from exc
        paths = model_paths(workout)
        if not self.model_exists(workout):
            raise ModelNotReadyError(f"No trained model is available for {workout}.")
        try:
            model = joblib.load(paths["model"])
            encoder = joblib.load(paths["encoder"])
        except ModuleNotFoundError as exc:
            # Models saved with NumPy 2.x may pickle internal modules under
            # ``numpy._core``. Older NumPy releases expose the same modules
            # under ``numpy.core``. Alias them before retrying so existing
            # trained models remain usable without retraining.
            if not str(exc.name or "").startswith("numpy._core"):
                raise
            import numpy as np

            for module_name, module in list(sys.modules.items()):
                if module_name == "numpy.core" or module_name.startswith("numpy.core."):
                    sys.modules.setdefault(
                        module_name.replace("numpy.core", "numpy._core", 1),
                        module,
                    )
            sys.modules.setdefault("numpy._core", np.core)
            try:
                model = joblib.load(paths["model"])
                encoder = joblib.load(paths["encoder"])
            except ModuleNotFoundError as retry_exc:
                raise ModelNotReadyError(
                    "The saved model was created with a different NumPy version. "
                    "Run `python bootstrap.py` to refresh the project dependencies, "
                    "then start the live monitor again."
                ) from retry_exc
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        saved_features = tuple(metadata.get("feature_names", ()))
        strategy = str(metadata.get("feature_strategy", "universal_frame"))
        base_features = tuple(metadata.get("base_feature_names", ()))
        if strategy == "squat_rep_aggregate":
            schema_valid = (
                bool(base_features)
                and len(base_features) == len(set(base_features))
                and all(name in FEATURE_NAMES for name in base_features)
                and saved_features == repetition_feature_names(base_features)
            )
        elif strategy in _WINDOW_STRATEGIES:
            expected_base, expected_names, _ = _WINDOW_STRATEGIES[strategy]
            schema_valid = saved_features == expected_names and base_features == expected_base
        else:
            schema_valid = (
                bool(saved_features)
                and len(saved_features) == len(set(saved_features))
                and all(name in FEATURE_NAMES for name in saved_features)
            )
        if not schema_valid:
            raise ModelNotReadyError(
                f"The saved {workout} model uses an incompatible feature schema. Retrain it."
            )
        return model, encoder, metadata


class WorkoutPredictor:
    def __init__(self, workout: str, repository: ModelRepository | None = None) -> None:
        self.workout = workout
        self.model, self.encoder, self.metadata = (repository or ModelRepository()).load(workout)
        self.feature_strategy = str(self.metadata.get("feature_strategy", "universal_frame"))
        if self.feature_strategy == "squat_rep_aggregate" or self.feature_strategy in _WINDOW_STRATEGIES:
            saved_features = tuple(self.metadata["base_feature_names"])
        else:
            saved_features = tuple(self.metadata["feature_names"])
        feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        self._feature_indexes = np.asarray([feature_index[name] for name in saved_features], dtype=int)
        self.facing_normalized = bool(self.metadata.get("facing_normalized", False))
        self.smoother = PredictionSmoother()

    def predict(self, features: Sequence[float]) -> tuple[str, float]:
        if self.feature_strategy != "universal_frame":
            raise ModelNotReadyError(
                f"This {self.workout} model classifies completed repetitions, not single frames."
            )
        vector = np.asarray(features, dtype=np.float32)
        if vector.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, received {vector.size}.")
        if self.facing_normalized:
            vector = face_right(vector.reshape(1, -1), per_frame=True)[0][0]
        selected = vector[self._feature_indexes]
        probabilities = self.model.predict_proba(selected.reshape(1, -1))[0]
        index, confidence = self.smoother.update(probabilities)
        label = str(self.encoder.inverse_transform([index])[0])
        return label, confidence

    def predict_repetition(self, feature_rows: Sequence[Sequence[float]]) -> tuple[str, float]:
        if self.feature_strategy != "squat_rep_aggregate":
            raise ModelNotReadyError("This model does not use repetition-level features.")
        matrix = np.asarray(feature_rows, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
            received = matrix.shape[1] if matrix.ndim == 2 else matrix.size
            raise ValueError(
                f"Expected rows with {len(FEATURE_NAMES)} features, received {received}."
            )
        aggregated = _squat_repetition_vector(matrix, self._feature_indexes, self.facing_normalized)
        probabilities = self.model.predict_proba(aggregated.reshape(1, -1))[0]
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        label = str(self.encoder.inverse_transform([index])[0])
        return label, confidence


    def predict_window(
        self, rows: Sequence[Sequence[float]], timestamps_s: Sequence[float]
    ) -> tuple[str, float]:
        """Classify one completed repetition from its ~10 Hz frame window."""
        if self.feature_strategy not in _WINDOW_STRATEGIES:
            raise ModelNotReadyError("This model does not use repetition-window features.")
        vector = _WINDOW_STRATEGIES[self.feature_strategy][2](rows, timestamps_s)
        probabilities = self.model.predict_proba(vector.reshape(1, -1))[0]
        index = int(np.argmax(probabilities))
        return str(self.encoder.inverse_transform([index])[0]), float(probabilities[index])


def _import_training_stack() -> dict[str, object]:
    try:
        import joblib
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
        from sklearn.preprocessing import LabelEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Run `python -m pip install -r requirements.txt`."
        ) from exc
    return locals()


def _split_group_ids(group_rows: Iterable[tuple[str, str]], seed: int = 42) -> tuple[set[str], set[str], set[str]]:
    """Stratify whole source groups so related frames never leak across splits."""
    by_label: dict[str, list[str]] = {}
    for group_id, label in group_rows:
        by_label.setdefault(str(label), []).append(str(group_id))
    if len(by_label) < 2:
        raise DatasetError("Each workout requires at least two posture classes.")
    too_small = {label: len(ids) for label, ids in by_label.items() if len(ids) < 3}
    if too_small:
        detail = ", ".join(f"{label}: {count}" for label, count in sorted(too_small.items()))
        raise DatasetError(
            "At least three labeled repetitions per class are required for leakage-free "
            f"train/validation/test splits ({detail})."
        )

    rng = random.Random(seed)
    train: set[str] = set()
    validation: set[str] = set()
    test: set[str] = set()
    for label in sorted(by_label):
        ids = sorted(by_label[label])
        rng.shuffle(ids)
        # 15% of the real groups each for validation and testing (at least one),
        # so held-out scores rest on more than a single recording per class.
        held_out = max(1, round(0.15 * len(ids)))
        validation.update(ids[:held_out])
        test.update(ids[held_out : 2 * held_out])
        train.update(ids[2 * held_out :])
    return train, validation, test


def _split_rep_ids(rep_rows: Iterable[tuple[str, str]], seed: int = 42) -> tuple[set[str], set[str], set[str]]:
    """Backward-compatible repetition-level split helper used by core tests."""
    return _split_group_ids(rep_rows, seed)


def _metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, stack: dict[str, object]) -> EvaluationMetrics:
    accuracy_score = stack["accuracy_score"]
    precision_recall_fscore_support = stack["precision_recall_fscore_support"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return EvaluationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision),
        recall_macro=float(recall),
        f1_macro=float(f1),
        samples=int(len(y_true)),
    )


def _write_confusion_matrix(path: Path, matrix: np.ndarray, labels: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *labels])
        for label, row in zip(labels, matrix.tolist()):
            writer.writerow([label, *row])


def _aggregate_training_frame(
    frame: object, feature_columns: Sequence[str], builder: Callable[..., np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    samples: list[np.ndarray] = []
    labels: list[int] = []
    for _, repetition in frame.groupby("rep_id", sort=False):
        if builder is not None:
            repetition = repetition.sort_values("timestamp_ms")
        values = repetition.loc[:, feature_columns].to_numpy(dtype=np.float32)
        if builder is not None:
            samples.append(builder(values, repetition["timestamp_ms"].to_numpy(dtype=float) / 1000.0))
        else:
            samples.append(aggregate_repetition_features(values))
        labels.append(int(repetition["_encoded_label"].iloc[0]))
    if not samples:
        raise DatasetError("A dataset split contains no usable repetitions.")
    return np.stack(samples), np.asarray(labels, dtype=int)


def train_workout(
    dataset_path: str | Path, workout: str, seed: int = 42, use_synthetic: bool = True
) -> TrainingResult:
    """Train one workout model.

    Rows whose ``source_video`` starts with ``synthetic|`` are augmentations of a
    real recording (``synthetic|<parent>|<n>``). They are used for training only,
    and only when their parent recording is itself in the training split; all
    validation and test metrics come from real recordings.
    """
    if workout not in WORKOUT_CLASSES:
        raise DatasetError(f"Unsupported workout: {workout}")
    stack = _import_training_stack()
    pd = stack["pd"]
    RandomForestClassifier = stack["RandomForestClassifier"]
    LabelEncoder = stack["LabelEncoder"]
    confusion_matrix = stack["confusion_matrix"]
    joblib = stack["joblib"]

    dataset_path = Path(dataset_path)
    if not dataset_path.is_file():
        raise DatasetError(f"Dataset not found: {dataset_path}")
    frame = pd.read_csv(dataset_path)
    required = set(METADATA_COLUMNS) | set(FEATURE_NAMES)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DatasetError(f"Dataset is missing {len(missing)} required columns: {', '.join(missing[:8])}")
    frame = frame.loc[frame["workout"] == workout].copy()
    if frame.empty:
        raise DatasetError(f"The dataset has no rows for {workout}.")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["label", "rep_id", *FEATURE_NAMES])
    if frame.empty:
        raise DatasetError(f"All {workout} rows contain invalid or missing values.")

    observed_labels = set(frame["label"].astype(str))
    expected_labels = set(WORKOUT_CLASSES[workout])
    unexpected = sorted(observed_labels - expected_labels)
    missing_labels = sorted(expected_labels - observed_labels)
    if unexpected:
        raise DatasetError(f"{workout} contains unsupported labels: {', '.join(unexpected)}")
    if missing_labels:
        raise DatasetError(
            f"{workout} is missing required posture classes: {', '.join(missing_labels)}"
        )

    synthetic_rows = frame["source_video"].astype(str).str.startswith(SYNTHETIC_PREFIX)
    if not use_synthetic:
        frame = frame.loc[~synthetic_rows].copy()
        synthetic_rows = synthetic_rows.loc[frame.index]
    real_frame = frame.loc[~synthetic_rows]
    if real_frame.empty:
        raise DatasetError(f"The dataset has no real (non-synthetic) rows for {workout}.")

    reps = real_frame[["rep_id", "label"]].drop_duplicates()
    conflicting = reps.groupby("rep_id")["label"].nunique()
    if int((conflicting > 1).sum()):
        raise DatasetError("A repetition ID cannot have more than one label.")

    # A whole-video split is stronger than a repetition split when a recording
    # contains several repetitions of one class. Fall back to repetitions for
    # mixed-label videos created with the interactive labeler.
    split_column = "rep_id"
    split_groups = reps
    video_groups = real_frame[["source_video", "label"]].drop_duplicates()
    video_conflicts = video_groups.groupby("source_video")["label"].nunique()
    videos_per_label = video_groups.groupby("label")["source_video"].nunique()
    if not int((video_conflicts > 1).sum()) and not videos_per_label.empty and int(videos_per_label.min()) >= 3:
        split_column = "source_video"
        split_groups = video_groups
    train_ids, validation_ids, test_ids = _split_group_ids(
        split_groups[[split_column, "label"]].itertuples(index=False, name=None), seed
    )

    encoder = LabelEncoder()
    encoder.fit(frame["label"].astype(str))
    encoded = encoder.transform(frame["label"].astype(str))
    frame["_encoded_label"] = encoded

    keys = frame[split_column].astype(str)
    parents = keys.where(~synthetic_rows, keys.str.split("|").str[1])
    train_frame = frame.loc[parents.isin(train_ids)]
    validation_frame = frame.loc[(~synthetic_rows) & parents.isin(validation_ids)]
    test_frame = frame.loc[(~synthetic_rows) & parents.isin(test_ids)]

    model = RandomForestClassifier(
        n_estimators=600 if workout == "Squat" else 400,
        class_weight="balanced_subsample",
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
        oob_score=True,
    )
    base_feature_columns = list(SQUAT_MODEL_FEATURE_NAMES if workout == "Squat" else FEATURE_NAMES)
    facing_normalized = workout in FACING_NORMALIZED_WORKOUTS
    if workout == "Squat":
        squat_indexes = np.asarray([_FEATURE_INDEX[name] for name in base_feature_columns], dtype=int)

        def squat_builder(values: np.ndarray, _: np.ndarray) -> np.ndarray:
            return _squat_repetition_vector(values, squat_indexes, facing_normalized)

        all_columns = list(FEATURE_NAMES)
        train_x, train_truth = _aggregate_training_frame(train_frame, all_columns, squat_builder)
        validation_x, validation_truth = _aggregate_training_frame(validation_frame, all_columns, squat_builder)
        test_x, test_truth = _aggregate_training_frame(test_frame, all_columns, squat_builder)
        feature_columns = list(repetition_feature_names(base_feature_columns))
        feature_strategy = "squat_rep_aggregate"
    elif workout in WINDOW_WORKOUTS:
        feature_strategy, window_base, window_names, vectorize = WINDOW_WORKOUTS[workout]
        base_feature_columns = list(window_base)
        all_columns = list(FEATURE_NAMES)
        train_x, train_truth = _aggregate_training_frame(train_frame, all_columns, vectorize)
        validation_x, validation_truth = _aggregate_training_frame(validation_frame, all_columns, vectorize)
        test_x, test_truth = _aggregate_training_frame(test_frame, all_columns, vectorize)
        feature_columns = list(window_names)
    else:
        def frame_matrix(part: object) -> np.ndarray:
            rows = part.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
            if facing_normalized:
                rows = face_right(rows, per_frame=True)[0]
            return rows[:, [_FEATURE_INDEX[name] for name in base_feature_columns]]

        train_x = frame_matrix(train_frame)
        train_truth = train_frame["_encoded_label"].to_numpy()
        validation_x = frame_matrix(validation_frame)
        validation_truth = validation_frame["_encoded_label"].to_numpy()
        test_x = frame_matrix(test_frame)
        test_truth = test_frame["_encoded_label"].to_numpy()
        feature_columns = base_feature_columns
        feature_strategy = "universal_frame"

    model.fit(train_x, train_truth)
    validation_prediction = model.predict(validation_x)
    test_prediction = model.predict(test_x)

    validation_metrics = _metric_bundle(validation_truth, validation_prediction, stack)
    testing_metrics = _metric_bundle(test_truth, test_prediction, stack)
    labels_encoded = np.arange(len(encoder.classes_))
    matrix = confusion_matrix(test_truth, test_prediction, labels=labels_encoded)

    ensure_runtime_directories()
    paths = model_paths(workout)
    joblib.dump(model, paths["model"])
    joblib.dump(encoder, paths["encoder"])
    metadata = {
        "app_schema_version": 1,
        "workout": workout,
        "classes": encoder.classes_.tolist(),
        "feature_names": feature_columns,
        "base_feature_names": base_feature_columns,
        "feature_strategy": feature_strategy,
        "facing_normalized": facing_normalized,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "random_seed": seed,
        "split_group": split_column,
        "training_groups": len(train_ids),
        "validation_groups": len(validation_ids),
        "testing_groups": len(test_ids),
        "synthetic_used": bool(use_synthetic),
        "training_synthetic_rows": int(synthetic_rows.loc[train_frame.index].sum()),
        "training_real_rows": int((~synthetic_rows.loc[train_frame.index]).sum()),
        "training_repetitions": int(train_frame["rep_id"].nunique()),
        "validation_repetitions": int(validation_frame["rep_id"].nunique()),
        "testing_repetitions": int(test_frame["rep_id"].nunique()),
        "oob_score": float(getattr(model, "oob_score_", 0.0)),
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics_payload = {
        "workout": workout,
        "validation": asdict(validation_metrics),
        "testing": asdict(testing_metrics),
    }
    paths["metrics"].write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    _write_confusion_matrix(paths["confusion_matrix"], matrix, encoder.classes_.tolist())

    return TrainingResult(
        workout=workout,
        classes=tuple(str(value) for value in encoder.classes_),
        training_samples=len(train_truth),
        validation=validation_metrics,
        testing=testing_metrics,
        model_path=str(paths["model"]),
        encoder_path=str(paths["encoder"]),
        confusion_matrix_path=str(paths["confusion_matrix"]),
    )


def train_all_workouts(
    dataset_path: str | Path,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[TrainingResult]:
    stack = _import_training_stack()
    pd = stack["pd"]
    available = set(pd.read_csv(dataset_path, usecols=["workout"])["workout"].dropna().astype(str))
    workouts = [workout for workout in WORKOUT_CLASSES if workout in available]
    if not workouts:
        raise DatasetError("The dataset does not contain any supported workouts.")
    results: list[TrainingResult] = []
    for index, workout in enumerate(workouts, start=1):
        if progress:
            progress(workout, index, len(workouts))
        results.append(train_workout(dataset_path, workout))
    return results
