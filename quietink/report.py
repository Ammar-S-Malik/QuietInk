"""The sweep as a table and a figure, at the final step only so that no step is picked by its score.

    python -m quietink.report OUT_DIR       writes sweep.md and tradeoff.svg; reads the logs, needs no GPU
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from .sweep import RUNS, SETTINGS, STEPS, name

BASE = Path("runs/val-argus/scores.json")
SHARES = sorted({b for b, _ in SETTINGS})
# Blue and vermilion from the Okabe-Ito colour-blind-safe set. The markers differ in shape too.
SERIES = [(True, "with protection", "#0072B2"), (False, "without protection", "#D55E00")]
NOTE = f"One seed, three validation sheets, step {STEPS} only."


def read_sweep(sweep=RUNS) -> tuple[dict, dict]:
    """({setting: final validation}, {setting: why it is missing}); a setting is (share of backs, protection on)."""
    done, missing = {}, {(b, bool(p)): "not started" for b, p in SETTINGS}
    for file in sorted(Path(sweep).glob("*/args.json")):
        args = json.loads(file.read_text())
        key = (args["backs"], bool(args["protect"]))
        assert key not in done and missing.get(key, "not started") == "not started", f"two runs with the setting {key}"
        log = file.with_name("log.jsonl")
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        final = [r["val"] for r in rows if "val" in r and r["step"] == STEPS]
        if final:
            done[key] = final[-1]
            missing.pop(key, None)
        else:
            missing[key] = f"unfinished, at step {rows[-1]['step'] if rows else 0} of {STEPS}"
    return done, missing


def read_base(file=BASE) -> dict | None:
    """Argus V3 in the same shape as a run's validation, or None if it has not been scored."""
    if not Path(file).exists():
        return None
    sheets = json.loads(Path(file).read_text())["results"]["argus-v3"]
    return sheets | {"mean": {k: sum(m[k] for m in sheets.values()) / len(sheets) for k in ("auc", "false_ink")}}


def table(done: dict, missing: dict, base: dict | None) -> str:
    vals = list(done.values()) + ([base] if base else [])
    sheets = sorted(set(vals[0]) - {"mean"}) if vals else []
    assert all(set(v) == {*sheets, "mean"} for v in vals), "every row must be scored on the same sheets"
    short = [s.split("-")[0].lstrip("0") for s in sheets]
    head = ["backs", "protection", "mean false ink", "mean AUC", "blank side marked"]
    head += [f"{s} false ink" for s in short] + [f"{s} AUC" for s in short]

    def row(first, val):
        m = val["mean"]
        back = f"{m['back_at_level']:.1%}" if "back_at_level" in m else "-"
        return [*first, f"{m['false_ink']:.1%}", f"{m['auc']:.4f}", back,
                *(f"{val[s]['false_ink']:.1%}" for s in sheets), *(f"{val[s]['auc']:.4f}" for s in sheets)]

    rows = [head, ["---"] * len(head)]
    if base:
        rows.append(row(["Argus V3", "-"], base))
    for backs, protect in sorted({*done, *missing}, key=lambda k: (k[0], not k[1])):
        first = [f"{backs:.0%}", "on" if protect else "off"]
        if (backs, protect) in done:
            rows.append(row(first, done[backs, protect]))
        else:
            rows.append(first + [missing[backs, protect]] + [""] * (len(head) - 3))
    text = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    notes = [NOTE, "Blank side marked: share of the blank side above the front's 80% level. We train on it, so it is not evidence."]
    if not base:
        notes.append(f"Argus V3 is missing: no {Path(BASE).as_posix()} yet.")
    return f"{text}\n\n" + "\n".join(notes) + "\n"


def text(x, y, words, size=13, fill="#333", more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" {more}>{words}</text>'


def panel(left, title, metric, done, base) -> list[str]:
    top, width, height = 90, 330, 270
    points = {k: 100 * v["mean"][metric] for k, v in done.items()}
    level = 100 * base["mean"][metric] if base and metric in base["mean"] else None
    values = [*points.values()] + ([level] if level is not None else [])
    low, high = (min(values), max(values)) if values else (0, 100)
    gap = next(g for g in (1, 2, 5, 10, 20) if (high - low) / g <= 5)
    low, high = max(0, math.floor(low / gap) * gap - gap), math.ceil(high / gap) * gap + gap

    def px(backs):
        return left + 20 + backs / max(SHARES) * (width - 40)

    def py(v):
        return top + height * (high - v) / (high - low)

    out = [text(left, top - 16, title, 15, "#111", 'font-weight="bold"')]
    for v in range(low, high + 1, gap):
        out.append(f'<line x1="{left}" x2="{left + width}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e4e4e4"/>')
        out.append(text(left - 8, py(v) + 4, f"{v}%", 12, "#555", 'text-anchor="end"'))
    for b in SHARES:
        out.append(text(px(b), top + height + 20, f"{b:.0%}", 12, "#555", 'text-anchor="middle"'))
    out.append(text(left + width / 2, top + height + 42, "blank backs in each batch (% of patches)", 12, "#555", 'text-anchor="middle"'))

    labels = []                                        # (y, x, words, colour), placed last so that they can be spread out
    if level is not None:
        out.append(f'<line x1="{left}" x2="{left + width}" y1="{py(level):.1f}" y2="{py(level):.1f}" stroke="#555" '
                   f'stroke-width="1.5" stroke-dasharray="6 4"/>')
        labels.append((py(level), left + width + 8, "Argus V3", "#555"))
    for protect, words, colour in SERIES:
        got = [b for b in SHARES if b > 0 and (b, protect) in points]
        for a, b in zip(SHARES[1:], SHARES[2:]):       # no line across a setting that is missing
            if a in got and b in got:
                out.append(f'<line x1="{px(a):.1f}" y1="{py(points[a, protect]):.1f}" x2="{px(b):.1f}" '
                           f'y2="{py(points[b, protect]):.1f}" stroke="{colour}" stroke-width="2"/>')
        for b in got:
            x, y = px(b), py(points[b, protect])
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}"/>' if protect else
                       f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" fill="{colour}"/>')
        if got:
            labels.append((py(points[got[-1], protect]), px(got[-1]) + 11, words, colour))
    for (b, _), v in points.items():
        if b == 0:
            x, y = px(0), py(v)
            out.append(f'<path d="M{x:.1f} {y - 7:.1f}l7 7l-7 7l-7 -7z" fill="#111"/>')
            out.append(text(x - 7, y - 13, "no backs", 13, "#111", 'class="halo"'))
    last = -math.inf
    for y, x, words, colour in sorted(labels):
        last = max(y, last + 16)
        out.append(text(x, last + 4, words, 13, colour, 'class="halo"'))
    return out


def figure(done: dict, missing: dict, base: dict | None) -> str:
    note = NOTE + " The axes are cut to the data, not drawn from zero."
    if missing:
        note += " Not finished, so not shown: " + ", ".join(name(*k) for k in sorted(missing)) + "."
    body = [text(60, 36, "What training on blank backs does", 18, "#111", 'font-weight="bold"')]
    body += panel(60, "Written side: blank papyrus marked as ink", "false_ink", done, base)
    body += panel(590, "Blank side: area marked as ink", "back_at_level", done, base)
    body.append(text(60, 440, "Both at the level that finds 80% of the labelled ink. Lower is quieter. The no-backs control has protection on.", 12))
    body.append(text(60, 460, note, 12))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1070 480" font-family="Arial, sans-serif">\n'
            '<style>.halo{paint-order:stroke;stroke:#fff;stroke-width:4px}</style>\n'
            '<rect width="1070" height="480" fill="#fff"/>\n' + "\n".join(body) + "\n</svg>\n")


def main(argv) -> None:
    if len(argv) != 1:
        raise SystemExit(__doc__)
    out = Path(argv[0])
    done, missing = read_sweep()
    base = read_base()
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.md").write_text(table(done, missing, base))
    (out / "tradeoff.svg").write_text(figure(done, missing, base))
    print(table(done, missing, base))


if __name__ == "__main__":
    main(sys.argv[1:])
