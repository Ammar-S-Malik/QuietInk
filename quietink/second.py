"""The second attempt, by its rules in docs/protocol.md.

    python -m quietink.second train                      three seeds; finished ones are skipped
    python -m quietink.second freeze                     writes frozen2.json, once
    python -m quietink.second score                      the fresh scrolls: Argus V3, the 12 earlier models and the three new ones
    python -m quietink.second result [scores.json]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .decide import freeze
from .study import SEEDS, compare

NEW = "deep-backs"
RUNS, SCORES, FROZEN = Path("runs/second"), Path("runs/second-fresh"), Path("frozen2.json")
AUC_SLACK = 0.005


def checkpoint(name: str, seed: int) -> Path:
    if name == NEW:
        return RUNS / f"{NEW}-seed{seed}" / "step01000.pth"
    return Path(f"runs/sweep/{name}-protect/step01000.pth" if seed == 0 else f"runs/seeds/{name}-protect-seed{seed}/step01000.pth")


def by_scroll(sheets: dict, key: str) -> dict:
    """Windows averaged within each scroll. Sheet names start with the scroll."""
    groups: dict[str, list] = {}
    for sheet, m in sheets.items():
        groups.setdefault(sheet.split("-")[0], []).append(m[key])
    return {scroll: sum(v) / len(v) for scroll, v in groups.items()}


def overall(sheets: dict, key: str) -> float:
    v = by_scroll(sheets, key).values()
    return sum(v) / len(v)


def result(results: dict) -> dict:
    def seeds(name):
        return [results[f"{name}-seed{s}"] for s in SEEDS]

    false_ink = {(b, s): overall(r, "false_ink") for b, name in ((0.0, "backs00"), (1.0, NEW)) for s, r in zip(SEEDS, seeds(name))}
    c = compare(false_ink)[1.0]
    auc = {name: {k: sum(by_scroll(r, "auc")[k] for r in seeds(name)) / 3 for k in by_scroll(seeds(name)[0], "auc")} for name in ("backs00", NEW)}
    keeps = all(auc[NEW][k] >= auc["backs00"][k] - AUC_SLACK for k in auc[NEW])
    ours, argus = sum(false_ink[1.0, s] for s in SEEDS) / 3, overall(results["argus-v3"], "false_ink")
    success = c["says"] == "less false ink" and keeps
    return {**c, "auc": auc, "keeps_auc": keeps, "false_ink": ours, "argus": argus, "success": success,
            "better_model": success and ours < argus}


def table(results: dict) -> str:
    sheets = sorted(next(iter(results.values())))
    rows = ["| Model | " + " | ".join(sheets) + " | Average |", "|---" * (len(sheets) + 2) + "|"]
    for name, r in results.items():
        rows.append(f"| {name} | " + " | ".join(f"{r[s]['false_ink']:.1%} / {r[s]['auc']:.3f}" for s in sheets)
                    + f" | {overall(r, 'false_ink'):.1%} / {overall(r, 'auc'):.3f} |")
    return "\n".join(rows)


def main(argv) -> None:
    py = [sys.executable, "-m"]
    if argv[0] == "train":
        for s in SEEDS:
            out = checkpoint(NEW, s).parent
            if checkpoint(NEW, s).exists() and '"step": 1000, "val"' in (out / "log.jsonl").read_text():
                continue
            subprocess.run([*py, "quietink.train", "--out", str(out), "--backs", "0", "--free-backs", "2", "--save-memory",
                            "--check-every", "500", "--seed", str(s)], check=True)
    elif argv[0] == "freeze":
        freeze([checkpoint(NEW, s) for s in SEEDS], FROZEN)
    elif argv[0] == "score":
        names = [f"{n}-seed{s}={checkpoint(n, s)}" for n in ("backs00", NEW, "backs10", "backs25", "backs50") for s in SEEDS]
        subprocess.run([*py, "quietink.evaluate", "--role", "fresh", "--tta", "8", "--save", str(SCORES),
                        "argus-v3=weights/argus-v3.pth", *names], check=True)
    else:
        r = json.loads((Path(argv[1]) if argv[1:] else SCORES / "scores.json").read_text())["results"]
        print(table(r) + "\n\n" + json.dumps(result(r), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
