"""Prepared segments: a uint8 surface volume plus 2D ink / supervision maps, always stored in the layer order Argus V3 reads."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr

from .model import DEPTH

ROOT = Path(__file__).resolve().parents[1] / "data"
SEGMENTS = ROOT / "segments"
TEST_SCROLLS = ("0841", "1447", "0306B", "0846B")        # never trained on, never used to choose settings


def robust_lut(counts: np.ndarray) -> np.ndarray:
    """256-entry table for: clip to the 1st..99th percentile, centre on the median, divide by 1.4826 * MAD.

    Working from the histogram gives the same numbers as sorting all 1.1 million voxels of a patch, much faster.
    """
    n = int(counts.sum())
    grid = np.arange(256, dtype=np.float64)

    def quantile(values, weights, q):
        cum = np.cumsum(weights)
        pos = q * (n - 1)
        lo = int(np.floor(pos))
        a, b = values[np.searchsorted(cum, [lo, min(lo + 1, n - 1)], side="right")]
        return a + (b - a) * (pos - lo)

    clipped = np.clip(grid, quantile(grid, counts, 0.01), quantile(grid, counts, 0.99))
    med = quantile(clipped, counts, 0.5)
    dev = np.abs(clipped - med)
    order = np.argsort(dev, kind="stable")
    mad = quantile(dev[order], counts[order], 0.5) * 1.4826 + 1e-3
    return ((clipped - med) / mad).astype(np.float32)


def normalise(x: np.ndarray) -> np.ndarray:
    return robust_lut(np.bincount(x.reshape(-1), minlength=256))[x]


def to_back(x: np.ndarray) -> np.ndarray:
    """The same patch seen from the blank side: layers reversed, turned 90 degrees so the fibres run like a front's."""
    return np.ascontiguousarray(np.rot90(x[::-1], 1, (1, 2)))


class Segment:
    def __init__(self, path):
        path = Path(path)
        self.name = path.name
        self.info = json.loads((path / "info.json").read_text())
        self.scroll = self.info["scroll"]
        self.vol = zarr.open_array(str(path / "volume.zarr"), mode="r")
        with np.load(path / "labels.npz") as z:
            self.ink, self.sup = z["ink"] > 0, z["sup"] > 0
        self.shape = self.sup.shape

    @property
    def is_test(self) -> bool:
        return any(t in self.scroll for t in TEST_SCROLLS)

    def centres(self, step=8) -> np.ndarray:
        ys, xs = np.nonzero(self.sup[::step, ::step])
        return np.stack([ys, xs], 1) * step

    def crop(self, y0: int, x0: int, size: int, shift: int = 0, reverse: bool = False):
        """17 centred layers (moved by `shift`) and both label maps; anything outside the sheet is zero."""
        depth, h, w = self.vol.shape
        z0 = min(max((depth - DEPTH) // 2 + shift, 0), depth - DEPTH)
        if reverse:
            z0 = depth - DEPTH - z0
        a0, a1, b0, b1 = max(y0, 0), min(y0 + size, h), max(x0, 0), min(x0 + size, w)
        img = np.zeros((DEPTH, size, size), np.uint8)
        ink, sup = np.zeros((size, size), bool), np.zeros((size, size), bool)
        if a1 > a0 and b1 > b0:
            at = np.s_[a0 - y0:a1 - y0, b0 - x0:b1 - x0]
            img[(slice(None), *at)] = self.vol[z0:z0 + DEPTH, a0:a1, b0:b1]
            ink[at], sup[at] = self.ink[a0:a1, b0:b1], self.sup[a0:a1, b0:b1]
        return (img[::-1] if reverse else img), ink, sup


def write_segment(path, volume_chunks, shape, ink, sup, info) -> None:
    """`volume_chunks` yields (y0, x0, block) with block shaped (depth, h, w)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    vol = zarr.create_array(str(path / "volume.zarr"), shape=shape, chunks=(shape[0], 128, 128), dtype="u1",
                            zarr_format=2, overwrite=True, fill_value=0)
    for y0, x0, block in volume_chunks:
        block = block[:, :shape[1] - y0, :shape[2] - x0]
        vol[:, y0:y0 + block.shape[1], x0:x0 + block.shape[2]] = block
    np.savez_compressed(path / "labels.npz", ink=ink.astype(np.uint8), sup=sup.astype(np.uint8))
    (path / "info.json").write_text(json.dumps(info, indent=1))     # written last: marks the segment as complete


def list_segments(role: str) -> list[Segment]:
    paths = sorted(p.parent for p in SEGMENTS.glob("*/info.json"))
    return [Segment(p) for p in paths if json.loads((p / "info.json").read_text())["role"] == role]
