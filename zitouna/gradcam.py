"""Grad-CAM: the part of the photo that raised the score of a class."""
import numpy as np
import torch
from torch.nn.functional import interpolate

from .data import to_input


def gradcam(net, x, target=None):
    """Heat maps in 0-1 for a normalised batch, and the class explained."""
    keep = {}
    hook = net.features[-1].register_forward_hook(lambda m, i, o: keep.update(a=o))
    try:
        x = x.requires_grad_(True)
        out = net(x)
        t = out.argmax(1) if target is None else torch.as_tensor(target, device=x.device)
        grad = torch.autograd.grad(out.gather(1, t[:, None]).sum(), keep["a"])[0]
    finally:
        hook.remove()
    cam = (grad.mean((2, 3), keepdim=True) * keep["a"]).sum(1, keepdim=True).clamp(min=0)
    cam = interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.amax((1, 2), keepdim=True).clamp(min=1e-8)
    return cam.detach().cpu().numpy(), t.cpu().numpy()


def heat(net, images, target=None, batch=32):
    """Grad-CAM maps for a uint8 image array."""
    dev = next(net.parameters()).device
    out = []
    for i in range(0, len(images), batch):
        t = None if target is None else target[i:i + batch]
        out.append(gradcam(net, to_input(torch.from_numpy(images[i:i + batch]).to(dev)), t)[0])
    return np.concatenate(out)


def share_on_leaf(cams, masks):
    """Part of the heat that falls on the leaf, one value per photo."""
    return (cams * masks).sum((1, 2)) / np.maximum(cams.sum((1, 2)), 1e-8)


def sharpest_possible(masks, grid=(6, 8)):
    """The leaf itself, blurred to the grid of Grad-CAM: the best share a map can reach."""
    m = torch.from_numpy(masks.astype(np.float32))[:, None]
    small = torch.nn.functional.adaptive_avg_pool2d(m, grid)
    return interpolate(small, m.shape[2:], mode="bilinear", align_corners=False)[:, 0].numpy()


def random_maps(n, shape, grid=(6, 8), seed=42):
    """Random maps with the same coarse grid as Grad-CAM."""
    g = torch.Generator().manual_seed(seed)
    return interpolate(torch.rand(n, 1, *grid, generator=g), shape, mode="bilinear", align_corners=False)[:, 0].numpy()


def paint_over(images, masks, maps, share):
    """Cover the given share of each leaf, highest map values first, with the leaf's own median colour."""
    out = images.copy()
    for i, (m, h) in enumerate(zip(masks, maps)):
        at = np.flatnonzero(m)
        first = at[np.argsort(-h.ravel()[at], kind="stable")[:round(share * len(at))]]
        flat = out[i].reshape(-1, 3)
        flat[first] = np.median(images[i][m], 0)
    return out
