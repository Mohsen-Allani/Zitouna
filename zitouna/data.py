"""Images in memory, augmentation on the graphics card, and data splits."""
import cv2
import numpy as np
import pandas as pd
import torch

from .config import CACHE, CLASSES, RAW, RESULTS
from .same_leaf import read

SIZE = (256, 192)  # width, height: keeps the 4:3 shape of the photos
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_split():
    """One row per photo: path, label, leaf group, and split or fold."""
    df = pd.read_csv(RESULTS / "splits.csv")
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    return df


def load_images(df):
    """Photos as a uint8 RGB array, cached on disk."""
    file = CACHE / f"images_{SIZE[0]}x{SIZE[1]}.npy"
    if not file.exists():
        a = np.stack([cv2.resize(read(RAW / p), SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1]
                      for p in df["path"]])
        np.save(file, a)
    return np.load(file)


def load_masks(shape=SIZE):
    """Leaf masks at the size of the model input."""
    m = np.load(CACHE / "masks.npy")
    return np.stack([cv2.resize(x, shape, interpolation=cv2.INTER_LINEAR) for x in m]) > 0


def to_input(x):
    """uint8 N,H,W,3 batch to a normalised tensor on the same device."""
    x = x.permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def only_leaf(images, masks, value=127):
    """Replace everything around the leaf with one flat grey."""
    out = images.copy()
    out[~masks] = value
    return out


def augment(x, gen):
    """Random flips, rotation, zoom, shift and light changes on a batch in 0-1."""
    n, _, h, w = x.shape
    dev = x.device
    r = lambda lo, hi: torch.rand(n, device=dev, generator=gen) * (hi - lo) + lo
    a, s = r(-0.5, 0.5), r(0.85, 1.15)
    fx = torch.where(r(0, 1) < 0.5, -1.0, 1.0)
    fy = torch.where(r(0, 1) < 0.5, -1.0, 1.0)
    k = h / w
    row1 = torch.stack([fx * a.cos() / s, -fy * a.sin() * k / s, r(-0.1, 0.1)], 1)
    row2 = torch.stack([fx * a.sin() / k / s, fy * a.cos() / s, r(-0.1, 0.1)], 1)
    grid = torch.nn.functional.affine_grid(torch.stack([row1, row2], 1), x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    v = lambda t: t.view(n, 1, 1, 1)
    x = x * v(r(0.75, 1.25))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * v(r(0.8, 1.2)) + m
    g = x.mean(1, keepdim=True)
    x = (x - g) * v(r(0.75, 1.25)) + g
    tint = 1 + (torch.rand(n, 3, 1, 1, device=dev, generator=gen) - 0.5) * 0.16
    return (x * tint).clamp(0, 1)
