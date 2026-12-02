import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_windows import FOLDS, load_samples  # noqa: E402
from workout_monitor import crunch  # noqa: E402

samples = load_samples(Path(r"C:\claude\datasets\standing_side_crunches.csv"), crunch.window_vector)
real = samples[~samples.synthetic].reset_index(drop=True)
X = np.stack(real.vector.to_numpy())
videos = sorted(real.video.unique())
fold_of = {}
for label, g in real.groupby("label"):
    for i, v in enumerate(sorted(g.video.unique())):
        fold_of[v] = i % FOLDS
fold = real.video.map(fold_of).to_numpy()
pred = np.empty(len(real), dtype=object)
for f in range(FOLDS):
    m = RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=0, min_samples_leaf=2)
    m.fit(X[fold != f], real.label[fold != f]); pred[fold == f] = m.predict(X[fold == f])
real["ok"] = pred == real.label
real["pred"] = pred
per_video = real.groupby(["label", "video"]).agg(reps=("ok", "size"), acc=("ok", "mean")).round(2)
per_video.index = [(l, v[-10:-4]) for l, v in per_video.index]
print(per_video.to_string())
print("\nconfusion (rows=true):")
print(pd.crosstab(real.label, real.pred))

names = crunch.CRUNCH_EXTRA_FEATURE_NAMES
extras = pd.DataFrame(X[:, -len(names):], columns=names)
extras["label"] = real.label
print("\nmedian extra features by class:")
print(extras.groupby("label").median().round(2).T.to_string())
