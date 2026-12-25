"""Are the training sheets stored written side first?   python -m quietink.check_layers

Argus V3 should read a sheet clearly better from its written side than from its back. A sheet that fails would teach the model that
ink is blank, so training must not start: the exit code is 1 until every sheet passes. Sheets already checked are not read again.
"""
from __future__ import annotations

import json
import sys

from .compare import load_reader_fn
from .data import ROOT, list_segments
from .score import metrics

MARGIN = 0.05                      # AUC the written side must be ahead by


def main() -> int:
    file = ROOT / "layer-check.json"
    done = json.loads(file.read_text()) if file.exists() else {}
    sheets = list_segments("train") + list_segments("val")
    todo = [s for s in sheets if s.name not in done]
    read = load_reader_fn("weights/argus-v3.pth") if todo else None
    for s in todo:
        front, back = (metrics(read(s, reverse=r), s.ink, s.sup)["auc"] for r in (False, True))
        done[s.name] = {"front": front, "back": back}
        file.write_text(json.dumps(done, indent=1))
        print(f"{s.name[:44]:44s} front {front:.3f}  back {back:.3f}  {'ok' if front >= back + MARGIN else 'FAILS'}", flush=True)
    bad = [s.name for s in sheets if done[s.name]["front"] < done[s.name]["back"] + MARGIN]
    print(f"{len(sheets) - len(bad)} of {len(sheets)} sheets pass" + "".join(f"\n  fails: {n}" for n in bad), flush=True)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
