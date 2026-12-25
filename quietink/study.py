"""The backup study's comparison across seeds, by the rule in docs/protocol.md.

    python -m quietink.study                   validation sheets, step 1,000 of every run
    python -m quietink.study scores.json       the same rule on test scores, with models named like backs10-seed2
    python -m quietink.study scores.json --figure seeds.svg [baseline.json]       both, one dot per seed; the baseline adds Argus V3
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .decide import mean_false_ink, read_base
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


def figure(panels: list[tuple[str, dict, float | None]]) -> str:
    """One panel per (title, scores, Argus V3's false ink): a dot for each seed and a bar for their mean, on one shared scale."""
    values = [100 * v for _, scores, _ in panels for v in scores.values()] + [100 * a for *_, a in panels if a is not None]
    low, high = int(min(values)) // 2 * 2 - 2, int(max(values)) // 2 * 2 + 4
    top, height, width = 90, 270, 380

    def py(v):
        return top + height * (high - v) / (high - low)

    def text(x, y, words, size=12, fill="#555", more=""):
        return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" {more}>{words}</text>'

    out = [text(60, 36, "False ink on the written side, three seeds each", 18, "#111", 'font-weight="bold"')]
    for n, (title, scores, argus) in enumerate(panels):
        left = 60 + n * 500
        out.append(text(left, top - 16, title, 15, "#111", 'font-weight="bold"'))
        for v in range(low, high + 1, 2):
            out.append(f'<line x1="{left}" x2="{left + width}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e4e4e4"/>')
            out.append(text(left - 8, py(v) + 4, f"{v}%", more='text-anchor="end"'))
        if argus is not None:
            y = py(100 * argus)
            out.append(f'<line x1="{left}" x2="{left + width}" y1="{y:.1f}" y2="{y:.1f}" stroke="#555" stroke-width="1.5" stroke-dasharray="6 4"/>')
            out.append(text(left + width + 6, y + 4, "Argus V3"))
        shares = sorted({b for b, _ in scores})
        for i, b in enumerate(shares):
            x = left + (i + 0.5) * width / len(shares)
            colour, got = "#0072B2" if b else "#111", [100 * scores[b, s] for s in SEEDS if (b, s) in scores]
            mean = py(sum(got) / len(got))
            out.append(f'<line x1="{x - 24:.1f}" x2="{x + 24:.1f}" y1="{mean:.1f}" y2="{mean:.1f}" stroke="{colour}" stroke-width="2"/>')
            for s in SEEDS:
                if (b, s) in scores:
                    out.append(f'<circle cx="{x + 12 * (s - 1):.1f}" cy="{py(100 * scores[b, s]):.1f}" r="5" fill="{colour}" fill-opacity=".75"/>')
            out.append(text(x, top + height + 20, f"{b:.0%} backs" if b else "no backs", more='text-anchor="middle"'))
    out.append(text(60, 410, "At the level that finds 80% of the labelled ink. Lower is quieter. Dots: seeds 0, 1 and 2, left to right. Bar: their mean. "
                    "All with protection."))
    out.append(text(60, 430, "The axes are cut to the data, not drawn from zero. The two panels use different sheets and passes."))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {60 + 500 * len(panels)} 450" font-family="Arial, sans-serif">\n'
            '<rect width="100%" height="100%" fill="#fff"/>\n' + "\n".join(out) + "\n</svg>\n")


def main(argv) -> None:
    if "--figure" not in argv:
        return print(table(read_scores(argv[0]) if argv else read_validation()))
    test, _, out, *base = argv
    argus = mean_false_ink(json.loads(Path(base[0]).read_text())["results"]["argus-v3"]) if base else None
    Path(out).write_text(figure([("Validation, three sheets", read_validation(), mean_false_ink(read_base())),
                                 ("Test, five sheets", read_scores(test), argus)]))


if __name__ == "__main__":
    main(sys.argv[1:])
