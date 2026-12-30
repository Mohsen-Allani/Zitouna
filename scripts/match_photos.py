"""Compare photos with each other and save how strongly each pair matches.

Compared pairs: the 15 most similar photos of each photo, and neighbouring file names within a class.
Writes photos.csv, masks.npy, pairs.csv and the SIFT details in data/cache/.
"""
import hashlib
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One thread per worker: they would otherwise compete for the processor.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zitouna.config import CACHE, CLASSES, RAW
from zitouna.same_leaf import describe, inliers

WORKERS = 4
_D = None


def _load():
    """Open the details as shared files, so the workers do not copy them."""
    global _D
    _D = tuple(np.load(CACHE / f"sift_{k}.npy", mmap_mode="r") for k in ("xy", "des", "ptr"))


def _match(chunk):
    xy, des, ptr = _D
    f = lambda i: (xy[ptr[i]:ptr[i + 1]], des[ptr[i]:ptr[i + 1]].astype(np.float32) / 255)
    return [max(inliers(f(i), f(j)), inliers(f(j), f(i))) for i, j in chunk]


def embed(crops):
    """ImageNet features of the leaf crops, averaged over the two directions."""
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    net.classifier = torch.nn.Identity()
    net = net.cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 64):
            x = torch.from_numpy(crops[i:i + 64, :, :, ::-1].copy()).cuda()
            x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
            out.append((net(x) + net(torch.rot90(x, 2, (2, 3)))).cpu())
    e = torch.cat(out).numpy()
    e -= e.mean(0)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for cls in CLASSES:
        for p in sorted((RAW / cls).iterdir(), key=lambda p: p.name.lower()):  # same order on every system
            stem = p.stem.upper()
            rows.append(dict(path=f"{cls}/{p.name}", label=cls,
                             pattern=re.sub(r"\d+", "N", stem),
                             number=int((re.findall(r"\d+", stem) or ["0"])[-1]),
                             md5=hashlib.md5(p.read_bytes()).hexdigest()))
    df = pd.DataFrame(rows)
    with ProcessPoolExecutor(WORKERS) as ex:
        desc = list(ex.map(describe, [RAW / p for p in df["path"]], chunksize=16))
    print("photos", len(df), "no leaf found", sum(d is None for d in desc), flush=True)
    blank = (np.full((224, 224, 3), 127, np.uint8), np.zeros((150, 200), np.uint8),
             np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    desc = [d or blank for d in desc]
    crops = np.stack([d[0] for d in desc])
    np.save(CACHE / "masks.npy", np.stack([d[1] for d in desc]))
    ptr = np.concatenate([[0], np.cumsum([len(d[2]) for d in desc])])
    np.save(CACHE / "sift_xy.npy", np.concatenate([d[2] for d in desc]))
    np.save(CACHE / "sift_des.npy", np.concatenate([d[3] for d in desc]))
    np.save(CACHE / "sift_ptr.npy", ptr)
    df["leaf_area"] = [d[1].mean() for d in desc]
    df["details"] = np.diff(ptr)
    df.to_csv(CACHE / "photos.csv", index=False)
    del desc

    emb = embed(crops)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    pairs = set()
    for i, near in enumerate(np.argpartition(-sim, 15, axis=1)[:, :15]):
        pairs.update((min(i, int(j)), max(i, int(j))) for j in near)
    for _, g in df.groupby(["label", "pattern"]):
        order = g.sort_values(["number", "path"]).index.to_numpy()
        for k in range(1, 6):
            pairs.update((int(min(a, b)), int(max(a, b))) for a, b in zip(order, order[k:]))
    pairs = sorted(pairs)
    print("pairs to compare", len(pairs), flush=True)
    chunks = [pairs[i:i + 200] for i in range(0, len(pairs), 200)]
    score = []
    with ProcessPoolExecutor(WORKERS, initializer=_load) as ex:
        for k, r in enumerate(ex.map(_match, chunks)):
            score += r
            if k % 40 == 0:
                print(f"  {len(score)}/{len(pairs)}", flush=True)
    out = pd.DataFrame(pairs, columns=["i", "j"])
    out["inliers"] = score
    out["cosine"] = sim[out["i"], out["j"]].round(4)
    out.to_csv(CACHE / "pairs.csv", index=False)


if __name__ == "__main__":
    main()
