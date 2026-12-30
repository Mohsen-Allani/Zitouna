"""Guess the label from the surface around the leaf only. Writes results/background_only.npz."""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zitouna.background import surroundings
from zitouna.config import CACHE, RESULTS, SEED
from zitouna.data import load_split

df = load_split()
masks = np.load(CACHE / "masks.npy")
x = np.array([surroundings(p, m) for p, m in zip(df["path"], masks)])
y, fold = df["y"].to_numpy(), df["fold"].to_numpy()
dev = np.flatnonzero(fold >= 0)
models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
    "forest": RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=4),
}
out = {"index": dev, "y": y[dev]}
print("largest class:", round(np.bincount(y[dev]).max() / len(dev), 3))
for name, m in models.items():
    p = np.zeros((len(df), 3))
    for k in range(5):
        tr, te = np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)
        p[te] = m.fit(x[tr], y[tr]).predict_proba(x[te])
    out[f"p_{name}"] = p[dev]
    print(name, "accuracy", round((p[dev].argmax(1) == y[dev]).mean(), 3))
np.savez_compressed(RESULTS / "background_only.npz", **out)
