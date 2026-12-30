"""Find the leaf in a photo."""
import cv2
import numpy as np

SIZE = (400, 300)  # working size (width, height)


def _poly(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w - 0.5, y / h - 0.5
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1)


_BASIS = _poly(SIZE[1], SIZE[0])


def leaf_mask(bgr):
    """Boolean mask of the leaf, at the size of the input image.

    The background is a plain surface, so its colour is modelled as a smooth
    surface fitted to the pixels that do not look like the leaf. The leaf is
    the largest region that differs from that surface.
    """
    small = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    keep = np.zeros((h, w), bool)
    m = 30
    keep[:m], keep[-m:], keep[:, :m], keep[:, -m:] = True, True, True, True
    basis = _BASIS.reshape(-1, 6)
    flat = lab.reshape(-1, 3)
    dist = None
    for _ in range(6):
        k = keep.reshape(-1)
        coef, *_ = np.linalg.lstsq(basis[k][::15], flat[k][::15], rcond=None)
        res = (flat - basis @ coef)
        # Lightness counts less: a shadow is darker but keeps its colour.
        d = np.sqrt((0.35 * res[:, 0]) ** 2 + res[:, 1] ** 2 + res[:, 2] ** 2)
        scale = np.median(d[k]) * 1.4826 + 0.6
        keep = (d < 3.0 * scale).reshape(h, w)
        dist = d.reshape(h, w)
    blur = cv2.GaussianBlur(dist, (0, 0), 1.5)
    t, _ = cv2.threshold(np.clip(blur * 4, 0, 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = (blur * 4 > max(t * 0.75, 12)).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_cc, stats, cent = cv2.connectedComponentsWithStats(raw)
    if n < 2:
        return np.zeros(bgr.shape[:2], bool)
    centre = np.array([w / 2, h / 2])
    far = np.linalg.norm((cent[1:] - centre) / centre, axis=1)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA] * np.exp(-far)))
    one = (lab_cc == best).astype(np.uint8)
    contours, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(one, contours, -1, 1, cv2.FILLED)
    return cv2.resize(one, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
