import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_windows import load_samples  # noqa: E402
from workout_monitor import leg_raise  # noqa: E402

samples = load_samples(Path(r"C:\claude\datasets\standing_leg_raises.csv"), leg_raise.window_vector)
real = samples[~samples.synthetic].reset_index(drop=True)
X = np.stack(real.vector.to_numpy())
names = leg_raise.LEG_RAISE_EXTRA_FEATURE_NAMES
extras = pd.DataFrame(X[:, -len(names):], columns=names)
extras["label"] = real.label
print(f"{len(real)} reps from {real.video.nunique()} videos")
print("\nmedian / 5th-95th percentile of the key features by class:")
for col in ("raise_peak", "raise_range", "torso_lean_peak_abs", "torso_lean_range", "torso_lean_mean"):
    print(f"  {col}")
    print(extras.groupby("label")[col].describe(percentiles=[0.05, 0.5, 0.95])[["5%", "50%", "95%"]].round(2).to_string().replace("\n", "\n    "))

# Near-duplicate recordings: videos whose average rep looks (almost) identical.
video_means = pd.DataFrame(X).groupby(real.video.to_numpy()).mean()
video_label = real.groupby("video").label.first()
Z = (video_means - video_means.mean()) / (video_means.std() + 1e-9)
tree = linkage(Z.to_numpy(), method="average", metric="euclidean")
for cut in (4.0, 8.0, 16.0):
    clusters = fcluster(tree, t=cut, criterion="distance")
    video_group = pd.Series(clusters, index=video_means.index)
    sizes = video_group.value_counts()
    print(f"\ncluster cut {cut}: {sizes.size} groups from {len(video_means)} videos; videos in multi-video groups: {int(sizes[sizes > 1].sum())}")
    groups = real.video.map(video_group).to_numpy()
    y = real.label.to_numpy()
    scores = []
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        model = RandomForestClassifier(200, class_weight="balanced_subsample", n_jobs=-1, random_state=0, min_samples_leaf=2)
        model.fit(X[train], y[train])
        scores.append((model.predict(X[test]) == y[test]).mean())
    print(f"  grouped CV accuracy with duplicates kept together: {np.mean(scores):.3f}  folds={np.round(scores, 3).tolist()}")
