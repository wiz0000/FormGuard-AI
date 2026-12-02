"""Standing still with occasional 1-3 frame landmark glitches: does the lift detector fire?"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workout_monitor.march import segment_lifts  # noqa: E402

rng = np.random.default_rng(1)
fps, seconds = 30, 60
t = np.arange(fps * seconds) / fps
for label, noise in (("clean standing", 0.015), ("noisy standing", 0.03)):
    left = -0.65 + rng.normal(0, noise, t.size)
    right = -0.65 + rng.normal(0, noise, t.size)
    glitches = 0
    for start in rng.choice(t.size - 5, size=60, replace=False):  # about one glitch per second
        width = int(rng.integers(1, 4))
        side = left if rng.random() < 0.5 else right
        side[start : start + width] += rng.uniform(0.25, 0.9)
        glitches += 1
    events = segment_lifts(t, left, right)
    print(f"{label:15s}: {glitches} injected 1-3 frame glitches -> {len(events)} false lifts")
