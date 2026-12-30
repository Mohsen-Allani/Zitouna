"""Scores from saved predictions, with uncertainty measured over leaves."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .config import RESULTS

PRED = RESULTS / "predictions"


def load(tag, folds=range(5)):
    """Predictions of one experiment; the folds are joined back together."""
    names = [tag] if (PRED / f"{tag}.npz").exists() else [f"{tag}_f{k}" for k in folds]
    parts = [np.load(PRED / f"{n}.npz") for n in names]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    order = np.argsort(out["index"])
    return {k: v[order] for k, v in out.items()}


def history(tag):
    return json.loads((PRED / f"{tag}.json").read_text())


def accuracy(y, p):
    return float((p.argmax(1) == y).mean())


def macro_f1(y, p):
    return float(f1_score(y, p.argmax(1), average="macro"))


def interval(y, p, leaf, score=accuracy, rounds=2000, seed=42):
    """95% interval, drawing whole leaves with replacement."""
    rng = np.random.default_rng(seed)
    _, g = np.unique(leaf, return_inverse=True)
    members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    s = []
    for _ in range(rounds):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        s.append(score(y[i], p[i]))
    return tuple(np.percentile(s, [2.5, 97.5]))


def difference(y, pa, pb, leaf, rounds=5000, seed=42):
    """Accuracy of a minus accuracy of b, with its 95% interval over leaves."""
    d = (pa.argmax(1) == y).astype(float) - (pb.argmax(1) == y)
    t = pd.DataFrame({"leaf": leaf, "d": d}).groupby("leaf")["d"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(t), (rounds, len(t)))
    s = t[pick, 0].sum(1) / t[pick, 1].sum(1)
    return float(d.mean()), tuple(np.percentile(s, [2.5, 97.5]))


def confusion(y, p):
    return confusion_matrix(y, p.argmax(1), labels=[0, 1, 2])


def calibration_error(y, p, bins=10):
    """Mean gap between the stated confidence and the real accuracy."""
    c, ok = p.max(1), p.argmax(1) == y
    b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum(abs(c[b == k].mean() - ok[b == k].mean()) * (b == k).mean()
                     for k in range(bins) if (b == k).any()))
