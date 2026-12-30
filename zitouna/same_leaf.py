"""Group photos that show the same physical leaf.

Several photos were taken of most leaves. If they are spread over training and
test, the test score measures memory. Two photos are linked when local details
of the leaf (veins, spots, edge) match under one geometric transformation.
"""
import cv2
import numpy as np

from .leaf import leaf_mask

cv2.setNumThreads(1)


def read(path):
    """Read an image; works with non-ASCII paths on Windows."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def describe(path):
    """Mask, upright leaf crop and SIFT details of one photo."""
    img = read(path)
    mask = leaf_mask(img)
    m8 = mask.astype(np.uint8)
    ys, xs = np.nonzero(m8)
    if len(xs) < 200:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    if w < h:
        w, h, angle = h, w, angle + 90
    side = max(w, 1) * 1.08
    M = cv2.getRotationMatrix2D((cx, cy), angle, 224 / side)
    M[:, 2] += 112 - np.array([cx, cy])
    crop = cv2.warpAffine(img, M, (224, 224), flags=cv2.INTER_AREA)
    keep = cv2.warpAffine(m8, M, (224, 224), flags=cv2.INTER_NEAREST) > 0
    crop[~keep] = 127
    x0, x1, y0, y1 = max(xs.min() - 20, 0), xs.max() + 20, max(ys.min() - 20, 0), ys.max() + 20
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.02)
    kp, des = sift.detectAndCompute(gray, cv2.erode(m8, np.ones((5, 5), np.uint8))[y0:y1, x0:x1])
    if des is None:
        des = np.zeros((0, 128), np.float32)
    xy = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    des = np.round(255 * np.sqrt(des / (des.sum(1, keepdims=True) + 1e-7))).astype(np.uint8)
    small = cv2.resize(m8, (200, 150), interpolation=cv2.INTER_NEAREST)
    return crop, small, xy, des


def inliers(a, b, ratio=0.8, tol=6.0):
    """Number of details of photo a found at a consistent place in photo b."""
    (xa, da), (xb, db) = a, b
    if len(xa) < 8 or len(xb) < 8:
        return 0
    sim = da @ db.T
    two = np.argpartition(-sim, 1, axis=1)[:, :2]
    s = np.take_along_axis(sim, two, 1)
    order = np.argsort(-s, 1)
    two, s = np.take_along_axis(two, order, 1), np.take_along_axis(s, order, 1)
    d = np.sqrt(np.maximum(2 - 2 * s, 0))
    ok = d[:, 0] < ratio * d[:, 1]
    if ok.sum() < 6:
        return 0
    src, dst = xa[ok], xb[two[ok, 0]]
    # Many points matched to one point carry no geometric information.
    _, first = np.unique(two[ok, 0], return_index=True)
    src, dst = src[first], dst[first]
    if len(src) < 6:
        return 0
    M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                  ransacReprojThreshold=tol, maxIters=1000)
    if M is None:
        return 0
    sv = np.linalg.svd(M[:, :2], compute_uv=False)
    if sv[1] < 0.3 or sv[0] > 3.3 or sv[0] / sv[1] > 2.5 or np.linalg.det(M[:, :2]) < 0:
        return 0
    return int(inl.sum())


def components(n, pairs):
    """Connected components: a group number for each of n photos."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(i)] = find(j)
    roots = {}
    return np.array([roots.setdefault(find(i), len(roots)) for i in range(n)])
