"""Reader V5 as a comparison, read with its author's own code and default settings.

V5 is a different network (21 layers, 384 px tiles, its own normalisation), so it does not go through `score.predict`.
Its weights are CC BY-NC 4.0: we only score it, and never train from it.   uv sync --extra compare
"""
from __future__ import annotations

import numpy as np
import torch

from .data import Segment
from .model import load_model
from .score import predict

MARGIN = 192                                 # half a V5 tile of context around the supervised part


def is_reader_v5(checkpoint: dict) -> bool:
    return checkpoint.get("format") == "reader-v5"


def predict_v5(model, seg: Segment, *, passes=1, reverse=False, device="cuda") -> np.ndarray:
    """Ink probability on the whole sheet grid; only the supervised part (plus a margin) is read, the rest stays 0."""
    from reader_v5 import read_slab

    ys, xs = np.nonzero(seg.sup)
    h, w = seg.shape
    at = np.s_[max(ys.min() - MARGIN, 0):min(ys.max() + 1 + MARGIN, h), max(xs.min() - MARGIN, 0):min(xs.max() + 1 + MARGIN, w)]
    out = np.zeros(seg.shape, np.float32)
    out[at] = read_slab(model, seg.vol[(slice(None), *at)], reverse=reverse, passes=passes, batch_size=4, device=device)[0]
    return out


def load_reader_fn(path, *, patch=256, tta=1, device="cuda"):
    """`read(segment, reverse=False) -> ink map` for any checkpoint we compare."""
    if is_reader_v5(torch.load(path, map_location="cpu", weights_only=True)):
        from reader_v5 import load_reader

        if tta == 2:
            raise SystemExit("Reader V5 reads in 1, 4 or 8 passes, not 2")
        v5 = load_reader(path, device)
        return lambda seg, reverse=False: predict_v5(v5, seg, passes=tta, reverse=reverse, device=device)
    model = load_model(path).to(device).eval()
    return lambda seg, reverse=False: predict(model, seg, patch=patch, tta=tta, reverse=reverse, device=device)
