"""Ink map of a rendered surface volume.   python -m quietink.read sheet.zarr --model weights/argus-v3.pth --out ink.png

The volume is uint8, (layers, height, width), at about 9 um: a plain zarr array or an OME-zarr group (level 0 is read).
The model is any checkpoint in the Reader V3 / Argus V3 format. The picture uses the same fixed brightness as `pictures`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import zarr
from PIL import Image

from .data import Segment
from .model import DEPTH, load_model
from .pictures import grey
from .score import predict


class Volume(Segment):
    """A volume without labels: everything that is not empty in the middle layer gets read."""

    def __init__(self, path):
        vol = zarr.open(str(path), mode="r")
        if isinstance(vol, zarr.Group):
            if "0" not in vol:
                raise SystemExit(f"{path}: a zarr group without a level '0'")
            vol = vol["0"]
        if vol.ndim != 3 or vol.dtype != np.uint8:
            raise SystemExit(f"{path}: need uint8 (layers, height, width), got {vol.dtype} {vol.shape}")
        if vol.shape[0] < DEPTH:
            raise SystemExit(f"{path}: need at least {DEPTH} layers, got {vol.shape[0]}")
        self.vol = vol
        self.sup = vol[vol.shape[0] // 2] > 0
        self.ink = np.zeros_like(self.sup)
        self.shape = self.sup.shape
        if not self.sup.any():
            raise SystemExit(f"{path}: the middle layer is empty")


class FullPrecision(torch.nn.Module):
    """`predict` runs in bfloat16, which is quick on a GPU but over 100 times slower than float32 on many processors."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        with torch.autocast("cpu", enabled=False):
            return self.model(x)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("volume", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reverse", action="store_true", help="read from the other side (layers in reverse order)")
    ap.add_argument("--tta", type=int, choices=(1, 2, 4, 8), default=1, help="average this many turns and mirrors")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--npy", action="store_true", help="also save the raw probabilities next to the picture")
    a = ap.parse_args(argv)
    volume = Volume(a.volume)
    model = load_model(a.model).to(a.device)
    if a.device == "cpu":
        model = FullPrecision(model)
    prob = predict(model, volume, tta=a.tta, reverse=a.reverse, device=a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grey(prob)).save(a.out)
    print(a.out)
    if a.npy:
        np.save(a.out.with_suffix(".npy"), prob)
        print(a.out.with_suffix(".npy"))


if __name__ == "__main__":
    main()
