"""One training recipe for every network."""
import numpy as np
import torch
from torch import nn

from .data import MEAN, STD, augment, to_input
from .models import build, freeze_statistics, probabilities


# Photos sent to the 4 GB card at once; gradients are added up to a full batch.
PIECE = {"mobilenet_v2": 16, "efficientnet_b0": 16, "efficientnet_b2": 16}


def fit(name, x, y, val=None, epochs=None, seed=42, batch=32, log=print,
        surfaces=None, augmented=True, weighted=True, head_only=False):
    """Train a network on uint8 images x and labels y.

    The number of epochs is fixed in advance, so the validation photos are only
    used to report a score, never to stop at a lucky epoch.

    surfaces = (leaf masks of x, empty surfaces): half of the leaves are then
    placed on a random surface, so the surface says less about the label.

    augmented, weighted and head_only remove one step of the recipe, to
    measure what it brings.
    """
    torch.manual_seed(seed)
    gen = torch.Generator("cuda").manual_seed(seed)
    order = np.random.default_rng(seed)
    scratch = name == "small_cnn"
    epochs = epochs or (30 if scratch else 12)
    torch.backends.cudnn.benchmark = True
    net = build(name).cuda()
    x, y = torch.from_numpy(x), torch.from_numpy(np.asarray(y)).long()
    count = torch.bincount(y, minlength=3).float()
    weight = (count.sum() / 3 / count if weighted else torch.ones(3)).cuda()
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05, reduction="sum")
    head = list(net.classifier.parameters())
    ids = {id(p) for p in head}
    body = [p for p in net.parameters() if id(p) not in ids]
    if head_only:
        for q in body:
            q.requires_grad_(False)
    lr = (2e-3, 2e-3) if scratch else (3e-4, 2e-3)
    opt = torch.optim.AdamW([{"params": body, "lr": lr[0]}, {"params": head, "lr": lr[1]}],
                            weight_decay=0.02)
    steps = int(np.ceil(len(x) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(lr), epochs=epochs,
                                                steps_per_epoch=steps, pct_start=0.2)
    piece = PIECE.get(name, batch)
    mean, std = MEAN.cuda(), STD.cuda()
    history = []
    for epoch in range(epochs):
        net.train()
        if not scratch:
            freeze_statistics(net)
        total, right = 0.0, 0
        perm = torch.from_numpy(order.permutation(len(x)))
        for i in range(0, len(x), batch):
            idx = perm[i:i + batch]
            b = x[idx].cuda().permute(0, 3, 1, 2).float().div_(255)
            t = y[idx].cuda()
            if surfaces is not None:
                pick = torch.from_numpy(order.integers(0, len(surfaces[1]), len(idx)))
                g = torch.from_numpy(surfaces[1][pick.numpy()]).cuda().permute(0, 3, 1, 2).float().div_(255)
                m = torch.from_numpy(surfaces[0][idx.numpy()]).cuda().float()[:, None]
                m = torch.nn.functional.avg_pool2d(m, 3, 1, 1)
                move = torch.from_numpy(order.random(len(idx)) < 0.5).cuda().view(-1, 1, 1, 1)
                b = torch.where(move, m * b + (1 - m) * g, b)
            b = ((augment(b, gen) if augmented else b) - mean) / std
            opt.zero_grad(set_to_none=True)
            for bi, ti in zip(b.split(piece), t.split(piece)):
                out = net(bi)
                loss = loss_fn(out, ti) / weight[t].sum()
                loss.backward()
                total += loss.item() * len(idx)
                right += (out.argmax(1) == ti).sum().item()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        row = dict(epoch=epoch + 1, train_loss=total / len(x), train_acc=right / len(x))
        if not np.isfinite(row["train_loss"]):
            raise FloatingPointError(f"{name}: loss is not a number at epoch {epoch + 1}")
        if val is not None:
            p = probabilities(net, val[0], to_input)
            row["val_acc"] = float((p.argmax(1) == val[1]).mean())
        history.append(row)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return net.eval(), history
