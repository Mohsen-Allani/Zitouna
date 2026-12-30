"""Train every experiment and save its predictions. Safe to stop and restart.

Without options it runs everything: the cross-validation of notebook 4, the split by
photo, the recipe with one step removed, then the two final networks. Saved runs are
skipped. Cross-validation uses the development photos only. The test photos are
predicted by the final networks.

A run is written network:view. The view "photo" is the photo as taken, "leaf" has grey
around the leaf, and "mixed" puts half of the leaves on random surfaces.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from zitouna.config import CACHE, RESULTS, SEED, WEIGHTS
from zitouna.data import load_images, load_masks, load_split, only_leaf, to_input
from zitouna.models import probabilities
from zitouna.train import fit

PRED = RESULTS / "predictions"

RUNS = ["efficientnet_b0:photo", "efficientnet_b0:mixed", "efficientnet_b0:leaf", "mobilenet_v2:photo",
        "efficientnet_b2:photo", "small_cnn:photo"]
RANDOM = ["efficientnet_b0:photo"]
FINAL = ["efficientnet_b0:mixed", "efficientnet_b0:photo"]


def cool_down(limit=74, longest=90):
    """Rest between runs, at most 90 seconds, when the graphics card is hot."""
    def temp():
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return int(out.strip() or 0)
    start = time.time()
    while temp() >= limit and time.time() - start < longest:
        time.sleep(5)
    return temp()


# Each one takes a single step out of the recipe.
WITHOUT = {"noaug": dict(augmented=False), "noweight": dict(weighted=False), "headonly": dict(head_only=True)}


def run(tag, model, view, train, test, df, images, swapped, seed=SEED, keep=False, without=None):
    """Train on some photos, predict the others and save the result. keep also saves the weights."""
    file, weights = PRED / f"{tag}.npz", WEIGHTS / f"{tag}.pth"
    if file.exists() and (weights.exists() or not keep):
        print("already done:", tag, flush=True)
        return
    print(f"{tag}: {len(train)} training photos, {len(test)} evaluated, card at {cool_down()} C", flush=True)
    start = time.time()
    y = df["y"].to_numpy()
    x = images["leaf" if view == "leaf" else "photo"]
    surfaces = None
    if view == "mixed":
        surfaces = (images["mask"][train], np.load(CACHE / "ground.npy", mmap_mode="r")[train])
    net, history = fit(model, x[train], y[train], (x[test], y[test]), seed=seed, surfaces=surfaces,
                       log=lambda s: print(s, flush=True), **WITHOUT.get(without, {}))
    out = {"index": test, "y": y[test], "p": probabilities(net, x[test], to_input)}
    # The same leaves pasted on the surface of another photo, taken from another
    # class ("swapped") or, as a control, from the same class ("swapped_same").
    for name, x2 in swapped.items():
        out[f"p_{name}"] = probabilities(net, x2[test], to_input)
    out["p_grey"] = probabilities(net, images["leaf"][test], to_input)
    if keep:
        WEIGHTS.mkdir(exist_ok=True)
        torch.save(net.state_dict(), weights)
    PRED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **out)
    meta = dict(model=model, view=view, seed=seed, seconds=round(time.time() - start), history=history)
    (PRED / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"  accuracy {(out['p'].argmax(1) == out['y']).mean():.4f}  "
          f"other background {(out['p_swapped'].argmax(1) == out['y']).mean():.4f}  "
          f"{meta['seconds']} s", flush=True)
    del net
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=RUNS, help="cross-validation, split by leaf")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--final", nargs="*", default=FINAL, help="train on all development photos and predict the test photos")
    ap.add_argument("--without", nargs="*", default=list(WITHOUT), help="the chosen recipe with one step removed")
    ap.add_argument("--random", nargs="*", default=RANDOM, help="cross-validation, split by photo")
    a = ap.parse_args()
    df = load_split()
    photo, masks = load_images(df), load_masks()
    images = {"photo": photo, "leaf": only_leaf(photo, masks), "mask": masks}
    swapped = {n: np.load(CACHE / f"{n}.npy", mmap_mode="r") for n in ("swapped", "swapped_same")}
    fold, dev = df["fold"].to_numpy(), (df["split"] == "dev").to_numpy()
    for item in a.runs:
        model, view = item.split(":")
        for k in a.folds:
            run(f"cv_{model}_{view}_f{k}", model, view, np.flatnonzero(dev & (fold != k)),
                np.flatnonzero(dev & (fold == k)), df, images, swapped)
    for name in a.without:
        for k in a.folds:
            run(f"cv_efficientnet_b0_mixed_{name}_f{k}", "efficientnet_b0", "mixed", np.flatnonzero(dev & (fold != k)),
                np.flatnonzero(dev & (fold == k)), df, images, swapped, without=name)
    rnd = df["random_fold"].to_numpy()
    for item in a.random:
        model, view = item.split(":")
        for k in a.folds:
            run(f"random_{model}_{view}_f{k}", model, view, np.flatnonzero(dev & (rnd != k)),
                np.flatnonzero(dev & (rnd == k)), df, images, swapped)
    for item in a.final:
        model, view = item.split(":")
        run(f"final_{model}_{view}", model, view, np.flatnonzero(dev), np.flatnonzero(~dev),
            df, images, swapped, keep=True)


if __name__ == "__main__":
    main()
