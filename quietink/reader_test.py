"""Does the finding hold when training starts from Reader V3? By the rules in docs/protocol.md.

    python -m quietink.reader_test train         six runs; finished ones are skipped
    python -m quietink.reader_test freeze        writes frozen3.json, once
    python -m quietink.reader_test score         the five test sheets, then PHerc. 306B and 846B
    python -m quietink.reader_test result
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import second, study
from .decide import freeze

RUNS, SCORES, FROZEN = Path("runs/reader"), Path("runs/reader-scores"), Path("frozen3.json")
SETTINGS = {"backs00": 0.0, "backs50": 0.5}
RECIPE = ["--init", "weights/reader-v3.pth", "--protect", "0", "--lr", "0.0015", "--warmup", "200", "--steps", "1000",
          "--check-every", "1000", "--save-memory"]
NAMES = [f"{n}-seed{s}" for s in study.SEEDS for n in SETTINGS]


def checkpoint(name: str) -> Path:
    return RUNS / name / "step01000.pth"


def rows(results: dict, mean) -> str:
    keys = ("false_ink", "auc", "false_ink_at_half", "recall_at_half")
    out = ["| Model | False ink | AUC | Blank marked at 0.5 | Ink found at 0.5 |", "|---|---|---|---|---|"]
    for name, sheets in results.items():
        v = [mean(sheets, k) for k in keys]
        out.append(f"| {name} | {v[0]:.1%} | {v[1]:.3f} | {v[2]:.1%} | {v[3]:.1%} |")
    return "\n".join(out)


def judged(results: dict, mean) -> dict:
    """The study's rule on scores averaged by `mean`."""
    return study.compare({(b, s): mean(results[f"{n}-seed{s}"], "false_ink") for n, b in SETTINGS.items() for s in study.SEEDS})[0.5]


def plain(sheets: dict, key: str) -> float:
    return sum(m[key] for m in sheets.values()) / len(sheets)


def main(argv) -> None:
    py = [sys.executable, "-m"]
    if argv[0] == "train":
        for name in NAMES:
            log = RUNS / name / "log.jsonl"
            if checkpoint(name).exists() and '"step": 1000, "val"' in log.read_text():
                continue
            setting, seed = name.split("-seed")
            subprocess.run([*py, "quietink.train", "--out", str(RUNS / name), "--backs", str(SETTINGS[setting]), "--seed", seed, *RECIPE], check=True)
    elif argv[0] == "freeze":
        freeze([checkpoint(n) for n in NAMES], FROZEN)
    elif argv[0] == "score":
        ours = [f"{n}={checkpoint(n)}" for n in NAMES]
        public = ["reader-v3=weights/reader-v3.pth", "reader-v3-dr=weights/reader-v3-DR_SL_5050.pth"]
        for role, models in (("test", ours), ("fresh", public + ours)):
            subprocess.run([*py, "quietink.evaluate", "--role", role, "--tta", "8", "--save", str(SCORES / role), *models], check=True)
    else:
        for role, mean in (("test", plain), ("fresh", second.overall)):
            r = json.loads((SCORES / role / "scores.json").read_text())["results"]
            print(f"{role}\n{rows(r, mean)}\n{json.dumps(judged(r, mean))}\n")
            print(second.table(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
