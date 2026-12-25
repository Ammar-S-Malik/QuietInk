"""How much could the differences move with other patches of papyrus?   python -m quietink.ranges

A paired block bootstrap on saved maps. Every sheet is cut into 256 px blocks, blocks are drawn again with replacement inside each sheet,
and both sides of a comparison are measured on the same draw, each at its own level for 80% of the labelled ink. False ink is averaged over
seeds, then over sheets (or over scrolls, for the two later scrolls). The ranges cover which papyrus was labelled, not new seeds or new scrolls.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import SEGMENTS, Segment

BLOCK, BINS, DRAWS = 256, 2048, 2000
TEST = ("0841-w00", "0841-ag896", "0841-ag405", "1447-w058", "1447-w060")


def seeds(folder, name):
    return [f"runs/{folder}/{name}-seed{s}" for s in range(3)]


COMPARISONS = {          # what: (folder on the test sheets, ours, reference)
    "10% backs": (seeds("study-test", "backs10"), seeds("study-test", "backs00")),
    "25% backs": (seeds("study-test", "backs25"), seeds("study-test", "backs00")),
    "50% backs": (seeds("study-test", "backs50"), seeds("study-test", "backs00")),
    "published blank-back model against Reader V3": (["runs/gate1-dr/reader-v3-dr"], ["runs/gate1/reader-v3"]),
    "from Reader V3: 50% backs": (seeds("reader-scores/test", "backs50"), seeds("reader-scores/test", "backs00")),
    "from Reader V3: no backs against Reader V3 itself": (seeds("reader-scores/test", "backs00"), ["runs/gate1/reader-v3"]),
}
FRESH = {n: (seeds("second-fresh", m), seeds("second-fresh", "backs00"))
         for n, m in (("second recipe", "deep-backs"), ("10% backs", "backs10"), ("25% backs", "backs25"), ("50% backs", "backs50"))}
FRESH |= {
    "from Reader V3: 50% backs": (seeds("reader-scores/fresh", "backs50"), seeds("reader-scores/fresh", "backs00")),
    "from Reader V3: no backs against Reader V3 itself": (seeds("reader-scores/fresh", "backs00"), ["runs/reader-scores/fresh/reader-v3"]),
}


def histograms(prob, ink, sup) -> np.ndarray:
    """(blocks, 2, BINS): labelled blank and labelled ink pixels by probability, for every block with any label."""
    y, x = np.nonzero(sup)
    _, block = np.unique((y // BLOCK) * (sup.shape[1] // BLOCK + 1) + x // BLOCK, return_inverse=True)
    level = np.clip((prob[y, x] * BINS).astype(np.int64), 0, BINS - 1)
    n = block.max() + 1
    return np.bincount((block * 2 + ink[y, x]) * BINS + level, minlength=n * 2 * BINS).reshape(n, 2, BINS)


def false_ink(h, recall=0.8) -> np.ndarray:
    """(..., 2, BINS) counts -> share of blank papyrus at or above the level that finds `recall` of the ink."""
    above = np.cumsum(h[..., ::-1], -1) / np.maximum(h.sum(-1, keepdims=True), 1)
    at = (above[..., 1, :] >= recall).argmax(-1)
    return np.take_along_axis(above[..., 0, :], at[..., None], -1)[..., 0]


def sheet_draws(name: str, maps: list[str], draws=DRAWS, seed=0) -> dict[str, np.ndarray]:
    """{map: [value on the real sheet, then one value per draw]}. All maps share the draws."""
    seg = Segment(SEGMENTS / name)
    ink, sup = np.asarray(seg.ink) > 0, np.asarray(seg.sup) > 0
    out, times = {}, None
    for m in maps:
        h = histograms(np.load(f"{m}--{name}.npy"), ink, sup).astype(np.float32)
        if times is None:
            n = len(h)
            times = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws).astype(np.float32)
            times = np.vstack([np.ones((1, n), np.float32), times])
        out[m] = np.concatenate([false_ink((t @ h.reshape(n, -1)).reshape(-1, 2, BINS).astype(np.float64)) for t in np.array_split(times, 20)])
    return out


def table(comparisons, sheets, by_scroll) -> dict:
    maps = sorted({m for a, b in comparisons.values() for m in a + b})
    with ThreadPoolExecutor(3) as pool:
        values = list(pool.map(lambda s: sheet_draws(s, maps), sheets))
    scrolls = [s.split("-")[0] for s in sheets]
    weight = np.array([1 / scrolls.count(s) / len(set(scrolls)) if by_scroll else 1 / len(sheets) for s in scrolls])
    out = {}
    for what, (ours, ref) in comparisons.items():
        d = np.array([np.mean([v[m] for m in ours], 0) - np.mean([v[m] for m in ref], 0) for v in values])
        total = weight @ d
        out[what] = {"difference": total[0], "range": np.quantile(total[1:], [0.025, 0.975]).tolist(),
                     "sheets": {s: [r[0], *np.quantile(r[1:], [0.025, 0.975])] for s, r in zip(sheets, d)}}
    return out


def main() -> None:
    fresh = sorted({f.stem.split("--", 1)[1] for f in Path("runs/second-fresh").glob("backs00-seed0--*.npy")})
    out = {"test": table(COMPARISONS, TEST, False), "fresh": table(FRESH, fresh, True)}
    Path("runs/ranges.json").write_text(json.dumps(out, indent=1, default=float))
    for where, rows in out.items():
        for what, r in rows.items():
            print(f"{where:5s} {what:50s} {100 * r['difference']:+.1f} points [{100 * r['range'][0]:+.1f}, {100 * r['range'][1]:+.1f}]   "
                  + "  ".join(f"{s[:10]} {100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]" for s, v in r["sheets"].items()))


if __name__ == "__main__":
    main()
