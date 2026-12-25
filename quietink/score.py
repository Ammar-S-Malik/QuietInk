"""Whole-sheet prediction and the numbers we report."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .data import Segment, normalise


@torch.inference_mode()
def predict(model, seg: Segment, *, patch=256, batch=8, tta=1, reverse=False, device="cuda") -> np.ndarray:
    """Hann-blended ink probability over the supervised part of a sheet. tta=8 averages every turn and mirror."""
    h, w = seg.shape
    ys, xs = np.nonzero(seg.sup)
    half = patch // 2
    y0, y1 = max(ys.min() - half, 0), min(ys.max() + half, h)
    x0, x1 = max(xs.min() - half, 0), min(xs.max() + half, w)

    def starts(a, b):
        s = list(range(a, max(b - patch, a) + 1, half))
        return s if s[-1] + patch >= b else s + [b - patch]          # never leave an unread strip at the far edge

    tiles = [(y, x) for y in starts(y0, y1) for x in starts(x0, x1)
             if seg.sup[max(y, 0):y + patch, max(x, 0):x + patch].any()]
    ramp = np.hanning(patch + 2)[1:-1].astype(np.float32)
    win = np.outer(ramp, ramp)
    total = np.zeros((h + patch, w + patch), np.float32)
    weight = np.zeros_like(total)
    model.eval()

    def load(group):
        return np.stack([normalise(seg.crop(y, x, patch, reverse=reverse)[0]) for y, x in group])[:, None]

    groups = [tiles[i:i + batch] for i in range(0, len(tiles), batch)]
    with ThreadPoolExecutor(6) as pool:
        waiting = [pool.submit(load, g) for g in groups[:12]]
        for i, group in enumerate(groups):
            x = torch.from_numpy(waiting.pop(0).result()).to(device)
            if i + 12 < len(groups):
                waiting.append(pool.submit(load, groups[i + 12]))
            acc = 0
            for t in range(tta):
                k, mirror = t >> 1, t & 1
                xt = torch.rot90(x, k, (3, 4))
                xt = xt.flip(4) if mirror else xt
                with torch.autocast(device, dtype=torch.bfloat16):
                    p = model(xt)
                p = torch.sigmoid(p.float())
                p = p.flip(3) if mirror else p
                acc = acc + torch.rot90(p, -k, (2, 3))
            for (y, x_), p in zip(group, (acc / tta)[:, 0].cpu().numpy()):
                total[y:y + patch, x_:x_ + patch] += p * win
                weight[y:y + patch, x_:x_ + patch] += win
    return (total / np.maximum(weight, 1e-6))[:h, :w]


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact ROC AUC, ties counted as half."""
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, "left").astype(np.float64)
    upto = np.searchsorted(neg, pos, "right").astype(np.float64)
    return float((below + upto).mean() / 2 / len(neg))


def metrics(prob: np.ndarray, ink: np.ndarray, sup: np.ndarray, recall=0.8) -> dict:
    """false_ink is the headline: share of blank papyrus marked as ink at the level that finds 80% of the real ink."""
    pos, neg = prob[sup & ink], prob[sup & ~ink]
    level = float(np.quantile(pos, 1 - recall))
    tpr, fpr = float((pos >= 0.5).mean()), float((neg >= 0.5).mean())
    return {"auc": auc(pos, neg), "false_ink": float((neg >= level).mean()), "level": level,
            "bacc": (tpr + 1 - fpr) / 2, "recall_at_half": tpr, "false_ink_at_half": fpr}
