"""The settings we compare, one run after another.   python -m quietink.sweep [--table | --seeds]

Finished runs are skipped, so it can be stopped and started again. A half-finished run stops the sweep: look at it, move it away
and start again. The table shows the validation sheets only.
`--seeds` repeats the control and the protected settings with seeds 1 and 2, for the study in docs/protocol.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUNS = Path("runs/sweep")
SEED_RUNS = Path("runs/seeds")
STEPS = 1000
# The control (no backs) comes first. It keeps the protection, so only the backs differ from the `protect` runs.
SETTINGS = [(0.0, 1.0)] + [(b, p) for b in (0.25, 0.10, 0.50) for p in (1.0, 0.0)]


def name(backs: float, protect: float) -> str:
    return f"backs{backs * 100:02.0f}-{'protect' if protect else 'plain'}"


def table(runs=RUNS) -> str:
    rows = ["| run | step | false ink | AUC | back above level |", "|---|---|---|---|---|"]
    for log in sorted(Path(runs).glob("*/log.jsonl")):
        for r in map(json.loads, log.read_text().splitlines()):
            if "val" in r:
                m = r["val"]["mean"]
                rows.append(f"| {log.parent.name} | {r['step']} | {m['false_ink']:.1%} | {m['auc']:.4f} | {m['back_at_level']:.1%} |")
    return "\n".join(rows)


def seed_runs() -> list[tuple[Path, float, float, int]]:
    return [(SEED_RUNS / f"{name(b, 1.0)}-seed{seed}", b, 1.0, seed) for seed in (1, 2) for b in (0.0, 0.10, 0.25, 0.50)]


def main(argv) -> None:
    again = "--seeds" in argv
    if "--table" not in argv:
        for out, backs, protect, seed in seed_runs() if again else [(RUNS / name(b, p), b, p, 0) for b, p in SETTINGS]:
            if (out / f"step{STEPS:05d}.pth").exists() and f'"step": {STEPS}, "val"' in (out / "log.jsonl").read_text():
                continue
            subprocess.run([sys.executable, "-m", "quietink.train", "--out", str(out), "--steps", str(STEPS),
                            "--backs", str(backs), "--protect", str(protect), "--seed", str(seed)], check=True)
    print(table(SEED_RUNS if again else RUNS))


if __name__ == "__main__":
    main(sys.argv[1:])
