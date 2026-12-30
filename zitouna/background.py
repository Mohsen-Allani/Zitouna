"""How much of the label can be guessed without looking at the leaf?"""
import cv2
import numpy as np

from .config import RAW
from .same_leaf import read


def surroundings(path, mask):
    """Colour and light of the surface around the leaf: 30 numbers.

    The leaf and a wide margin around it are left out, so neither its colour
    nor the edge of its shadow is measured.
    """
    lab = cv2.cvtColor(cv2.resize(read(RAW / path), (200, 150), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    free = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    cells = []
    whole = lab[free] if free.any() else lab.reshape(-1, 3)
    for ys in (slice(0, 50), slice(50, 100), slice(100, 150)):
        for xs in (slice(0, 100), slice(100, 200)):
            c = lab[ys, xs][free[ys, xs]]
            cells.append(c.mean(0) if len(c) > 30 else whole.mean(0))
    texture = cv2.Laplacian(lab[:, :, 0], cv2.CV_32F)[free]
    grain = [np.abs(texture).mean() if free.any() else 0.0]
    return np.concatenate([np.array(cells).ravel(), whole.mean(0), whole.std(0),
                           np.percentile(whole, [10, 90], axis=0).ravel()[:5], grain])


SURFACES = ["white paper", "dark vignette", "wooden table"]


def surface(lab_mean, light_spread):
    """Name of the surface, from its mean colour and how uneven the light is."""
    l, a, b = lab_mean
    if a > 136 and b > 134:
        return "wooden table"
    if a < 125.5 and light_spread > 18:
        return "dark vignette"
    return "white paper"
