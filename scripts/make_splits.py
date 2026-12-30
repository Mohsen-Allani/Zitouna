"""Group photos by leaf, then build the locked test set and the folds.

Reads data/cache/pairs.csv (scripts/match_photos.py) and writes
results/splits.csv, the background-swapped images and results/swap_surfaces.csv,
which says from which photo each replacement surface comes.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zitouna.background import surface
from zitouna.config import CACHE, RAW, RESULTS, SEED
from zitouna.data import load_images, load_masks
from zitouna.same_leaf import components, read

MIN_DETAILS = 6  # shared details needed to call two photos the same leaf; merging too much is harmless


def surfaces(df, masks):
    names = []
    for path, m in zip(df["path"], masks):
        lab = cv2.cvtColor(cv2.resize(read(RAW / path), (200, 150), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2LAB).astype(np.float32)
        free = lab[cv2.dilate(m, np.ones((15, 15), np.uint8)) == 0]
        names.append(surface(free.mean(0), free[:, 0].std()))
    return names


def empty_surfaces(images, masks):
    """Every photo with its leaf painted over by the surface around it."""
    def one(i):
        hole = cv2.dilate(masks[i].astype(np.uint8), np.ones((9, 9), np.uint8))
        return cv2.inpaint(images[i], hole, 3, cv2.INPAINT_TELEA)
    with ThreadPoolExecutor(6) as ex:
        return np.stack(list(ex.map(one, range(len(images)))))


def paste(images, masks, grounds):
    """Each leaf on the given surface."""
    out = np.empty_like(images)
    for i, g in enumerate(grounds):
        a = cv2.GaussianBlur(masks[i].astype(np.float32), (0, 0), 0.8)[..., None]
        out[i] = (a * images[i] + (1 - a) * g).round()
    return out


def main():
    df = pd.read_csv(CACHE / "photos.csv")
    small = np.load(CACHE / "masks.npy")
    pairs = pd.read_csv(CACHE / "pairs.csv")
    code = pd.factorize(df["md5"])[0]
    links = list(pairs.loc[pairs["inliers"] >= MIN_DETAILS, ["i", "j"]].itertuples(index=False, name=None))
    links += [tuple(g.index[[0, k]]) for _, g in df.groupby(code) for k in range(1, len(g))]
    df["leaf"] = components(len(df), links)
    mixed = df.groupby("leaf")["label"].nunique()
    print("leaves:", df["leaf"].nunique(), " leaves with two labels:", int((mixed > 1).sum()))
    df["surface"] = surfaces(df, small)

    test = np.zeros(len(df), bool)
    cv = StratifiedGroupKFold(6, shuffle=True, random_state=SEED)
    test[next(cv.split(df, df["label"], df["leaf"]))[1]] = True
    df["split"] = np.where(test, "test", "dev")
    df["fold"] = df["random_fold"] = -1
    dev = np.flatnonzero(~test)
    d = df.iloc[dev]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for k, (_, v) in enumerate(cv.split(d, d["label"], d["leaf"])):
        df.loc[dev[v], "fold"] = k
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (_, v) in enumerate(cv.split(d, d["label"])):
        df.loc[dev[v], "random_fold"] = k
    assert not set(df.loc[test, "leaf"]) & set(df.loc[~test, "leaf"])
    assert (d.assign(f=df["fold"]).groupby("leaf")["f"].nunique() == 1).all()
    RESULTS.mkdir(exist_ok=True)
    df[["path", "label", "leaf", "surface", "split", "fold", "random_fold"]].to_csv(
        RESULTS / "splits.csv", index=False)
    print(pd.crosstab(df["label"], [df["split"]]))
    print(pd.crosstab(df["surface"], df["label"]))

    images, masks = load_images(df), load_masks()
    ground = empty_surfaces(images, masks)
    np.save(CACHE / "ground.npy", ground)
    rng = np.random.default_rng(SEED)
    lab = df["label"].to_numpy()
    donors = {name: [rng.choice(np.flatnonzero((lab == l) == same)) for l in lab]
              for name, same in (("swapped", False), ("swapped_same", True))}
    pd.DataFrame(donors).to_csv(RESULTS / "swap_surfaces.csv", index=False)
    for name, d in donors.items():
        np.save(CACHE / f"{name}.npy", paste(images, masks, (ground[k] for k in d)))


if __name__ == "__main__":
    main()
