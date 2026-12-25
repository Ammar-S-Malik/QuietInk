"""Does a cleaner-looking ink map stay better at equal ink found?   python -m quietink.trap docs/pictures/equal-ink

One picture for each test sheet, in the window with the most labelled ink. Top: the maps at one fixed brightness. Bottom: each map cut at the level
where it finds 80% of the labelled ink on the whole sheet. Reads maps saved by `evaluate`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import data
from .pictures import grey, window

SHEETS = ("0841-w00", "0841-ag896", "0841-ag405", "1447-w058", "1447-w060")
SIZE, PANEL, GAP = 1536, 512, 30
MAPS = {"Reader V3": "runs/gate1/reader-v3", "Reader V3 trained further with 50% blank backs": "runs/gate1-dr/reader-v3-dr"}
FOUND, FALSE, MISSED, BLANK, UNLABELLED = (255, 255, 255), (230, 85, 40), (110, 110, 110), (20, 20, 20), (60, 60, 60)


def marked(prob, ink, sup, level) -> np.ndarray:
    """Every pixel coloured by whether the map marks it at `level` and what the label says."""
    hit = prob >= level
    rgb = np.full((*prob.shape, 3), BLANK, np.uint8)
    for where, colour in ((~sup, UNLABELLED), (sup & ink & ~hit, MISSED), (sup & ink & hit, FOUND), (sup & ~ink & hit, FALSE)):
        rgb[where] = colour
    return rgb


def picture(sheet: str) -> Image.Image:
    seg = data.Segment(data.SEGMENTS / sheet)
    ink, sup = np.asarray(seg.ink) > 0, np.asarray(seg.sup) > 0
    y, x = window(ink, sup, SIZE)
    at = np.s_[y:y + SIZE, x:x + SIZE]
    image = Image.new("RGB", (2 * PANEL + GAP, 2 * PANEL + 98), "white")
    draw = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(19), ImageFont.load_default(14)
    draw.text((0, 34), "The ink map as you would see it", font=small, fill="black")
    draw.text((0, PANEL + 68), "The same maps, each set to find 80% of the sheet's labelled ink. White: ink found. Orange: false ink. "
              "Grey strokes: ink missed.", font=small, fill="black")
    for i, (title, path) in enumerate(MAPS.items()):
        prob = np.load(f"{path}--{sheet}.npy").astype(np.float32)
        level = np.quantile(prob[sup & ink], 0.2)
        blank = prob[sup & ~ink]
        here = prob[at][sup[at] & ~ink[at]]
        print(f"{sheet} {title}: marked at 0.5 {(blank >= .5).mean():.1%}, at the 80% level {(blank >= level).mean():.1%}, in this window {(here >= level).mean():.1%}")
        left = i * (PANEL + GAP)
        draw.text((left, 4), title, font=big, fill="black")
        for top, panel in ((56, grey(prob[at])), (PANEL + 90, marked(prob[at], ink[at], sup[at], level))):
            image.paste(Image.fromarray(panel).convert("RGB").resize((PANEL, PANEL), Image.Resampling.BOX), (left, top))
    return image


def main(out) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    for sheet in SHEETS:
        picture(sheet).save(Path(out) / f"{sheet}.png")


if __name__ == "__main__":
    main(sys.argv[1])
