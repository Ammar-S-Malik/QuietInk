"""Does "false ink" only hug the labelled strokes?   python -m quietink.margins

Labels drawn thinner than the ink would put false ink right beside the strokes. So we leave out blank papyrus within some distance
of labelled ink and measure again, at the same level (80% of the labelled ink found). Reads saved maps only; trains nothing.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .data import SEGMENTS, Segment

GAPS = (0, 4, 8, 16, 32, 64)            # pixels of about 9.4 um
RECALLS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
SHEETS = ("0841-w00", "0841-ag896", "0841-ag405", "1447-w058", "1447-w060")
MAPS = {"reader-v3": "gate1/reader-v3", "reader-v3-dr": "gate1-dr/reader-v3-dr", "argus-v3": "gate1/argus-v3", "reader-v5": "gate1-v5/reader-v5",
        **{f"backs{b}-seed{s}": f"study-test/backs{b}-seed{s}" for b in ("00", "50") for s in (0, 1, 2)},
        **{f"deep-backs-seed{s}": f"second-test/deep-backs-seed{s}" for s in (0, 1, 2)},
        **{f"from-v3-backs{b}-seed{s}": f"reader-scores/test/backs{b}-seed{s}" for b in ("00", "50") for s in (0, 1, 2)}}


def margins(prob, ink, sup, distance, gaps=GAPS, recall=0.8) -> dict:
    pos, blank = prob[sup & ink], sup & ~ink
    neg, far = prob[blank], distance[blank]
    level = np.quantile(pos, 1 - recall)
    return {"false_ink": [float((neg[far > g] >= level).mean()) for g in gaps],
            "blank_left": [float((far > g).mean()) for g in gaps],
            "by_recall": [float((neg >= v).mean()) for v in np.quantile(pos, [1 - q for q in RECALLS])],
            "level": float(level), "recall_at_half": float((pos >= 0.5).mean()), "marked_at_half": float((neg >= 0.5).mean()),
            "marked_at_half_far": float((neg[far > 16] >= 0.5).mean())}


def sheet(name: str) -> dict:
    seg = Segment(SEGMENTS / name)
    ink, sup = np.asarray(seg.ink) > 0, np.asarray(seg.sup) > 0
    distance = distance_transform_edt(~ink).astype(np.float32)
    return {m: margins(np.load(f"runs/{p}--{name}.npy").astype(np.float32), ink, sup, distance) for m, p in MAPS.items()}


def main() -> None:
    with ThreadPoolExecutor(3) as pool:
        results = dict(zip(SHEETS, pool.map(sheet, SHEETS)))
    Path("runs/margins.json").write_text(json.dumps(results, indent=1))
    mean = {m: {k: np.mean([results[s][m][k] for s in SHEETS], axis=0) for k in results[SHEETS[0]][m]} for m in MAPS}
    print("blank papyrus left  " + "  ".join(f">{g}px {v:.0%}" for g, v in zip(GAPS, mean["argus-v3"]["blank_left"])))
    for m, r in mean.items():
        print(f"{m:22s} " + " ".join(f"{v:6.1%}" for v in r["false_ink"])
              + f" | at 0.5: ink found {r['recall_at_half']:.1%}, blank marked {r['marked_at_half']:.1%}, beyond 16 px {r['marked_at_half_far']:.1%}")
    print("\nfalse ink when finding " + ", ".join(f"{q:.0%}" for q in RECALLS) + " of the labelled ink")
    for m, r in mean.items():
        print(f"{m:22s} " + " ".join(f"{v:6.1%}" for v in r["by_recall"]))
    for s in SHEETS:
        print(s, *(f"{m} " + "/".join(f"{results[s][m]['false_ink'][i]:.1%}" for i in (0, 3, 4)) for m in ("reader-v3", "reader-v3-dr")), sep="  ")


if __name__ == "__main__":
    main()
