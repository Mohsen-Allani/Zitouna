"""The scanned healthy olive leaves from Italy, framed like the training photos."""
import cv2
import numpy as np

from .config import ROOT
from .data import SIZE
from .same_leaf import read

FOLDER = ROOT / "data" / "italy" / "control"


def frame(img, height=0.75):
    """Centre the scan on a surface of its own edge colour, framed like the training photos."""
    w, h = SIZE
    k = height * h / img.shape[0]
    leaf = cv2.resize(img, (max(1, round(img.shape[1] * k)), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    edge = np.concatenate([leaf[0], leaf[:, 0], leaf[:, -1]])
    light = edge[edge.sum(1) >= np.median(edge.sum(1))]
    out = np.full((h, w, 3), np.median(light, 0), np.uint8)
    y, x = (h - leaf.shape[0]) // 2, (w - leaf.shape[1]) // 2
    out[y:y + leaf.shape[0], x:x + leaf.shape[1]] = leaf
    return out[:, :, ::-1]


def load_italy():
    """File name and framed image of every leaf."""
    files = sorted(FOLDER.glob("*.jpg"))
    return [p.name for p in files], np.stack([frame(read(p)) for p in files])
