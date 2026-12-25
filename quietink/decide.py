"""The rules in docs/protocol.md, applied by code instead of by eye.

    python -m quietink.decide choose                       pick a setting from runs/sweep, validation sheets only
    python -m quietink.decide freeze a.pth b.pth c.pth     list the final checkpoints; only then may they see the test sheets
    python -m quietink.decide verdict scores.json          rules 1 to 3; rule 4 (the letters) is for a person to judge
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .data import ROOT

BASE = "argus-v3"
AUC_SLACK = 0.005
FROZEN = ROOT.parent / "frozen.json"


def mean_false_ink(sheets: dict) -> float:
    return sum(m["false_ink"] for m in sheets.values()) / len(sheets)


def keeps_auc(ours: dict, base: dict) -> bool:
    assert ours.keys() == base.keys(), "both models must be scored on the same sheets"
    return all(ours[s]["auc"] >= base[s]["auc"] - AUC_SLACK for s in base)


def read_base(file=Path("runs/val-argus/scores.json")) -> dict:
    """Argus V3 on the validation sheets, scored the way `train.validate` scores every run: 256 px, one pass."""
    saved = json.loads(Path(file).read_text())
    assert (saved["patch"], saved["tta"]) == (256, 1), f"{file} must be scored with --patch 256 --tta 1, like the runs"
    return saved["results"][BASE]


def choose(base: dict, sweep=Path("runs/sweep")) -> dict:
    """`base`: Argus V3 on the validation sheets. Returns every candidate, the winner (or None) and the control's best step."""
    rows = []
    for log in sorted(Path(sweep).glob("*/log.jsonl")):
        args = json.loads((log.parent / "args.json").read_text())
        for r in map(json.loads, log.read_text().splitlines()):
            if "val" in r:
                sheets = {k: v for k, v in r["val"].items() if k != "mean"}
                rows.append({"run": log.parent.name, "step": r["step"], "backs": args["backs"],
                             "false_ink": mean_false_ink(sheets), "keeps_auc": keeps_auc(sheets, base)})
    fit = sorted((r for r in rows if r["keeps_auc"]), key=lambda r: r["false_ink"])
    winner = next((r for r in fit if r["backs"] > 0), None)
    return {"candidates": rows, "base": mean_false_ink(base), "winner": winner,
            "control": next((r for r in fit if r["backs"] == 0), None),
            "gate2_numbers": winner is not None and winner["false_ink"] < mean_false_ink(base)}


def freeze(paths, file=FROZEN) -> None:
    if Path(file).exists():
        raise SystemExit(f"{file} already exists: the models were frozen before, and that is meant to happen once")
    Path(file).write_text(json.dumps({"checkpoints": [str(p) for p in paths],
                                      "sha256": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]}, indent=1))


def verdict(results: dict) -> dict:
    """Every model in `results` other than the public ones is taken as one seed of ours."""
    base, out = results[BASE], {}
    for name, ours in results.items():
        if name.startswith(("argus", "reader")):
            continue
        assert ours.keys() == base.keys(), "both models must be scored on the same sheets"
        quieter = sum(ours[s]["false_ink"] < base[s]["false_ink"] for s in base)
        out[name] = {"quieter_on": quieter, "of": len(base), "keeps_auc": keeps_auc(ours, base),
                     "passes": quieter >= 4 and len(base) == 5 and keeps_auc(ours, base)}
    return {"seeds": out, "numbers_pass": len(out) == 3 and all(s["passes"] for s in out.values())}


def main(argv) -> None:
    if argv[0] == "choose":
        c = choose(read_base())
        print(f"Argus V3: false ink {c['base']:.1%}\n")
        for r in sorted(c["candidates"], key=lambda r: r["false_ink"]):
            print(f"{r['run']:18s} step {r['step']:5d}  false ink {r['false_ink']:.1%}  {'' if r['keeps_auc'] else 'out: loses AUC'}")
        print(f"\nwinner: {c['winner']}\ncontrol: {c['control']}\nquieter than Argus V3: {c['gate2_numbers']}")
    elif argv[0] == "freeze":
        freeze(argv[1:])
    elif argv[0] == "verdict":
        results = {}
        for f in argv[1:]:
            results |= json.loads(Path(f).read_text())["results"]
        print(json.dumps(verdict(results), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
