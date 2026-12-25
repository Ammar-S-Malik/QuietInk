"""The backup study's comparison across seeds, by the rule in docs/protocol.md.

    python -m quietink.study                   validation sheets, step 1,000 of every run
    python -m quietink.study scores.json       the same rule on test scores, with models named like backs10-seed2
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .decide import mean_false_ink
from .sweep import RUNS, SEED_RUNS, STEPS

SEEDS = (0, 1, 2)


def read_validation(folders=(RUNS, SEED_RUNS)) -> dict:
    """{(backs, seed): false ink} for the protected runs that reached the final step."""
    out = {}
    for folder in folders:
        for file in sorted(Path(folder).glob("*/args.json")):
            a = json.loads(file.read_text())
            log = file.with_name("log.jsonl")
            if not a["protect"] or not log.exists():
                continue
            for r in map(json.loads, log.read_text().splitlines()):
                if "val" in r and r["step"] == STEPS:
                    key = (a["backs"], a["seed"])
                    assert key not in out, f"two runs for {key}"
                    out[key] = mean_false_ink({k: v for k, v in r["val"].items() if k != "mean"})
    return out


def read_scores(file) -> dict:
    out = {}
    for name, sheets in json.loads(Path(file).read_text())["results"].items():
        if m := re.fullmatch(r"backs(\d\d)-seed(\d)", name):
            out[int(m[1]) / 100, int(m[2])] = mean_false_ink(sheets)
    return out


def compare(scores: dict) -> dict:
    """{backs: result} for each setting against the control with the same seed. Needs every seed, or it says so."""
    control = [scores.get((0.0, s)) for s in SEEDS]
    out = {}
    for backs in sorted({b for b, _ in scores} - {0.0}):
        ours = [scores.get((backs, s)) for s in SEEDS]
        if None in ours + control:
            out[backs] = {"says": "not finished"}
            continue
        diff = [a - b for a, b in zip(ours, control)]
        mean, spread = sum(diff) / len(diff), max(control) - min(control)
        same_way = all(d > 0 for d in diff) or all(d < 0 for d in diff)
        says = ("more false ink" if mean > 0 else "less false ink") if same_way and abs(mean) > spread else "no clear difference"
        out[backs] = {"diff": diff, "mean": mean, "control_spread": spread, "says": says}
    return out


def table(scores: dict) -> str:
    rows = ["| backs | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean difference from control | result |", "|---" * 6 + "|"]
    results = compare(scores)
    for backs in sorted({b for b, _ in scores}):
        cells = [f"{scores[backs, s]:.1%}" if (backs, s) in scores else "-" for s in SEEDS]
        r = results.get(backs, {"says": "control"})
        mean = f"{100 * r['mean']:+.1f} points" if "mean" in r else "-"
        rows.append(f"| {backs:.0%} | " + " | ".join(cells) + f" | {mean} | {r['says']} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table(read_scores(sys.argv[1]) if len(sys.argv) > 1 else read_validation()))
