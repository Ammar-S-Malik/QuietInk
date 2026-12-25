"""Extra checks on validation and already-read sheets.   python -m quietink.checks --out checks.json argus-v3=weights/argus-v3.pth ...

shuffled   PHerc. 139 w050 with its layers in a random order. A model that uses depth should get much worse.
blank      parts of w050 with no labelled ink nearby: the share marked as ink at the model's own 80% level for that sheet.
winners    the First Letters segments of PHerc. 343 and 211: share of papyrus at 0.5 or more, front and back. There are no ink
           labels, so this shows how much a model marks, not whether it is right. A quiet back means nothing for a model trained
           on backs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .compare import load_reader_fn
from .data import DEPTH, Segment, list_segments
from .score import auc, metrics

SHEET = "0139-20260302000001-w050_2026030220"
CLEAR = 256                                  # px from the nearest labelled ink; letters here are a few hundred px tall


class Shuffled:
    """A segment whose 17 layers come out in one fixed random order. Only for models read through `score.predict`."""

    def __init__(self, seg: Segment, seed=0):
        self.seg, self.order = seg, np.random.default_rng(seed).permutation(DEPTH)
        self.shape, self.sup, self.ink = seg.shape, seg.sup, seg.ink

    def crop(self, *args, **kw):
        img, ink, sup = self.seg.crop(*args, **kw)
        return img[self.order], ink, sup


def blank_area(ink: np.ndarray, sup: np.ndarray, clear=CLEAR, step=8) -> np.ndarray:
    """Supervised papyrus at least `clear` px from any labelled ink (measured on every 8th pixel)."""
    small = ink[::step, ::step]
    far = distance_transform_edt(~small) * step >= clear if small.any() else np.ones_like(small)
    return np.kron(far, np.ones((step, step), bool))[:ink.shape[0], :ink.shape[1]] & sup


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="name=path")
    p.add_argument("--out", required=True)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--tta", type=int, default=1)
    a = p.parse_args(argv)
    sheet = next(s for s in list_segments("val") if s.name == SHEET)
    blank, winners, out = blank_area(sheet.ink, sheet.sup), list_segments("extra"), {}
    for name, path in (m.split("=", 1) for m in a.models):
        read = load_reader_fn(path, patch=a.patch, tta=a.tta)
        prob = read(sheet)
        plain, mixed = metrics(prob, sheet.ink, sheet.sup), read(Shuffled(sheet))
        out[name] = {
            "shuffled": {"auc": plain["auc"], "auc_shuffled": auc(mixed[sheet.sup & sheet.ink], mixed[sheet.sup & ~sheet.ink])},
            "blank": {"px": int(blank.sum()), "at_level": float((prob[blank] >= plain["level"]).mean()),
                      "at_half": float((prob[blank] >= 0.5).mean())},
            "winners": {s.name: {side: float((read(s, reverse=r)[s.sup] >= 0.5).mean()) for side, r in (("front", False), ("back", True))}
                        for s in winners}}
        print(name, json.dumps(out[name]), flush=True)
        Path(a.out).write_text(json.dumps({"patch": a.patch, "tta": a.tta, "results": out}, indent=1))


if __name__ == "__main__":
    main()
