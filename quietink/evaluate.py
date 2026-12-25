"""Score checkpoints on whole sheets.   python -m quietink.evaluate --role val --tta 8 argus-v3=weights/argus-v3.pth ...

Test sheets are guarded: only the public baselines may be scored on them until `frozen.json` exists. That file lists the
sha256 of the final checkpoints and is written once, when the settings are frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .compare import load_reader_fn
from .data import ROOT, list_segments
from .score import metrics

BASELINES = {
    "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3": "Argus V3",
    "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a": "Reader V3",
    "c9104de92b4cc229fea09dfb0f07af7a6aea310ed24f0b0d625e24fa823fb08a": "Reader V3 DR_SL_5050",
    "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826": "Reader V5",
}


def allowed_on_test(path, *frozen_files) -> bool:
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    files = [Path(f) for f in frozen_files or (ROOT.parent / "frozen.json", ROOT.parent / "frozen2.json")]
    frozen = [h for f in files if f.exists() for h in json.loads(f.read_text())["sha256"]]
    return sha in BASELINES or sha in frozen


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="name=path")
    p.add_argument("--role", choices=["val", "train", "test", "fresh"], default="val")
    p.add_argument("--tta", type=int, default=1, choices=[1, 2, 4, 8])
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--back", action="store_true", help="also read the blank side")
    p.add_argument("--save", help="folder for the score table and the ink maps")
    a = p.parse_args(argv)
    models = dict(m.split("=", 1) for m in a.models)
    for name, path in models.items():
        if a.role in ("test", "fresh") and not allowed_on_test(path):
            raise SystemExit(f"{name} is not a baseline and not in frozen.json or frozen2.json: it may not see the test sheets yet")
    segments = list_segments(a.role)
    assert segments, f"no {a.role} sheets: run python -m quietink.fetch {a.role}"
    results = {}
    for name, path in models.items():
        read = load_reader_fn(path, patch=a.patch, tta=a.tta)
        for s in segments:
            prob = read(s)
            row = metrics(prob, s.ink, s.sup)
            if a.back:
                back = read(s, reverse=True)
                row |= {"back_auc": metrics(back, s.ink, s.sup)["auc"], "back_at_half": float((back[s.sup] >= 0.5).mean())}
            results.setdefault(name, {})[s.name] = row
            print(f"{name:14s} {s.name[:34]:34s} " + "  ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
            if a.save:
                folder = Path(a.save)
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{name}--{s.name}.npy", prob.astype(np.float16))
                (folder / "scores.json").write_text(json.dumps({"patch": a.patch, "tta": a.tta, "results": results}, indent=1))


if __name__ == "__main__":
    main()
