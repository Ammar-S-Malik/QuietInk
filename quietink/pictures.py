"""Side-by-side ink maps.   python -m quietink.pictures out/ runs/gate1/argus-v3 runs/gate1/reader-v3 ...

Each model is given as <folder saved by evaluate>/<model name>. Two rules keep the pictures honest: every map uses the same
fixed brightness (0.25 black, 0.75 white), and the window is chosen by the labels alone, never by how a map looks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import data

BLACK, WHITE = 0.25, 0.75
WINDOW, SHRINK, BAR = 1536, 2, 22


def window(ink: np.ndarray, sup: np.ndarray, size=WINDOW, step=64) -> tuple[int, int]:
    """Top-left corner of the window with the most labelled ink, among those that are mostly supervised."""
    def box_sums(mask):
        c = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        ys, xs = (np.arange(0, max(n - size, 0) + 1, step) for n in mask.shape)
        ye, xe = np.minimum(ys + size, mask.shape[0]), np.minimum(xs + size, mask.shape[1])
        return c[ye][:, xe] - c[ys][:, xe] - c[ye][:, xs] + c[ys][:, xs]

    s = box_sums(sup)
    score = np.where(s >= 0.8 * s.max(), box_sums(ink), -1)
    y, x = np.unravel_index(score.argmax(), score.shape)
    return int(y) * step, int(x) * step


def grey(prob: np.ndarray) -> np.ndarray:
    return (np.clip((prob - BLACK) / (WHITE - BLACK), 0, 1) * 255).astype(np.uint8)


def sheet_picture(ink, sup, maps: dict[str, np.ndarray], size=WINDOW) -> Image.Image:
    """Labels first, then every map. Unsupervised papyrus is mid grey in the label panel and untouched in the maps."""
    y, x = window(ink, sup, size)
    at = np.s_[y:y + size, x:x + size]
    panels = {"labels": np.where(sup, ink * 255, 90).astype(np.uint8)[at]}
    panels |= {name: grey(m[at].astype(np.float32)) for name, m in maps.items()}
    h, w = (n // SHRINK for n in panels["labels"].shape)
    out = Image.new("L", ((w + 6) * len(panels) - 6, h + BAR), 255)
    draw = ImageDraw.Draw(out)
    for i, (name, a) in enumerate(panels.items()):
        draw.text((i * (w + 6) + 4, 5), name, fill=0)
        out.paste(Image.fromarray(a).resize((w, h), Image.Resampling.BOX), (i * (w + 6), BAR))
    return out


def main(argv) -> None:
    out, models = Path(argv[0]), [Path(m) for m in argv[1:]]
    out.mkdir(parents=True, exist_ok=True)
    sheets = sorted({f.stem.split("--", 1)[1] for m in models for f in m.parent.glob(f"{m.name}--*.npy")})
    for sheet in sheets:
        seg = data.Segment(data.SEGMENTS / sheet)
        maps = {m.name: np.load(m.parent / f"{m.name}--{sheet}.npy") for m in models}
        sheet_picture(seg.ink, seg.sup, maps).save(out / f"{sheet}.png")
        print(out / f"{sheet}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
