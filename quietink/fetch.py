"""Download and prepare every sheet we use.   python -m quietink.fetch [train] [val] [test] [extra]

train, val  native 8-9 um volumes with domenicor046/reader-v2-labels (MIT), a random share of blocks per sheet
test        PHerc. 841 (team labels, 2026-09-18) and PHerc. 1447 (YoussefMoNader, CC BY-NC 4.0), whole sheets
fresh       PHerc. 306B and 846B from the OneSheet Bench (labels by vincentl065 and contributors, CC BY-NC 4.0)
extra       the First Letters segments of PHerc. 343 and 211, already read; no ink labels
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import requests
import tifffile
import zarr
from PIL import Image
from scipy.ndimage import binary_dilation

from .data import ROOT, SEGMENTS, TEST_SCROLLS, write_segment

S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
HF = "https://huggingface.co/datasets/"
LABELS = HF + "domenicor046/reader-v2-labels/resolve/main/"
SURFACES_1447 = HF + "YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"
BENCH = "https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip"
BENCH_SHA256 = "3eadc17459dafa977011ed2e00127872b4a51b42b6c0ac04fa2d00ef53ac70ad"
TILE, BLOCK, MAX_BLOCKS = 128, 6, 16
Image.MAX_IMAGE_PIXELS = None

# The three sheets Argus V3 used for checkpoint selection. Argus never trained on them, but Reader V3 (its start) did.
VAL = ("20260302000001-w050_2026030220", "20250511200236", "20250925212701-auto_grown_20250925212701")
TRAIN_PER_SCROLL = {"0139": 3, "0814": 3, "0500P2": 3, "0009B": 3, "0343P": 2, "0172": 2}
SHEETS_841 = {"w00": "20260220213127-w00", "ag896": "20260220214732-auto_grown_20260220144552896",
              "ag405": "20260221022814-auto_grown_20260220174252405"}

WINNERS = {"0343-first-letters": "PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/surface-volumes/"
                                 "8.64um-1.2m-116keV-volume-20250521140437.zarr",
           "0211-first-letters": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/surface-volumes/"
                                 "9.362um-1.2m-113keV-volume-20250821151803.zarr"}


def get(url: str, tries=6) -> bytes | None:
    """Bytes at `url`; None when the object does not exist (zarr leaves empty chunks out)."""
    for i in range(tries):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def read_tiles(url: str, tiles: np.ndarray):
    """Yield (y0, x0, block) for the wanted 128 px tiles of a remote surface volume."""
    meta = json.loads(get(f"{url}/0/.zarray"))
    cz, cy, cx = meta["chunks"]
    assert cz == meta["shape"][0] and cy == cx == TILE, meta
    sep = meta.get("dimension_separator", ".")
    codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None

    def one(key):
        raw = get(f"{url}/0/0{sep}{key[0]}{sep}{key[1]}")
        if raw is None:
            return None
        return key[0] * TILE, key[1] * TILE, np.frombuffer(codec.decode(raw) if codec else raw, np.uint8).reshape(cz, cy, cx)

    with ThreadPoolExecutor(24) as pool:
        yield from (b for b in pool.map(one, zip(*np.nonzero(tiles))) if b is not None)


def tiles_with(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((-(-h // TILE), -(-w // TILE)), bool)
    ys, xs = np.nonzero(mask)
    out[ys // TILE, xs // TILE] = True
    return out


def grow(tiles: np.ndarray) -> np.ndarray:
    """One extra tile all round, so a 256 px patch never runs into scan data we did not download."""
    return binary_dilation(tiles, np.ones((3, 3), bool))


def pick_blocks(has: np.ndarray, limit: int, rng) -> np.ndarray:
    corners = [(y, x) for y in range(0, has.shape[0], BLOCK) for x in range(0, has.shape[1], BLOCK)
               if has[y:y + BLOCK, x:x + BLOCK].any()]
    keep = np.zeros_like(has)
    for i in rng.permutation(len(corners))[:limit]:
        y, x = corners[i]
        keep[y:y + BLOCK, x:x + BLOCK] = True
    return keep & has


def labelled_sheets(role: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(get(LABELS + "manifest.csv").decode())))
    assert not any(t in r["object"] for r in rows for t in TEST_SCROLLS)
    if role == "val":
        return [r for r in rows if r["segment"] in VAL]
    rng, out = np.random.default_rng(0), []
    for scroll, n in TRAIN_PER_SCROLL.items():
        pool = [r for r in rows if r["object"] == scroll and r["segment"] not in VAL]
        out += [pool[i] for i in sorted(rng.permutation(len(pool))[:n])]
    return out


def fetch_labelled(row: dict, role: str) -> None:
    out = SEGMENTS / f"{row['object']}-{row['segment']}"
    if (out / "info.json").exists():
        return
    folder = ROOT / "reader-v2-labels" / row["object"] / row["segment"]
    z = int(row["label_z"])
    ink, sup = (np.asarray(zarr.open_group(str(folder / f"{row['segment']}_{kind}.zarr"), mode="r")["0"][z]) > 0
                for kind in ("inklabels", "supervision_mask"))
    url = S3 + row["surface_volume_s3"].rstrip("/")
    shape = json.loads(get(f"{url}/0/.zarray"))["shape"]
    assert tuple(shape[1:]) == sup.shape, (row["segment"], shape, sup.shape)
    core = pick_blocks(tiles_with(sup), MAX_BLOCKS, np.random.default_rng(1))
    sup &= np.kron(core, np.ones((TILE, TILE), bool))[:shape[1], :shape[2]]
    info = {"role": role, "scroll": row["object"], "source": url, "layers": "forward", "tiles": int(core.sum())}
    write_segment(out, read_tiles(url, grow(core)), shape, ink & sup, sup, info)


def read_label_841(url: str) -> np.ndarray:
    """Level 2 of a zarr v3 label (one sharded chunk), copied locally so the zarr library can read it."""
    local = ROOT / "labels-841" / url.split("/segments/")[1].replace("/", "_")
    (local / "c/0").mkdir(parents=True, exist_ok=True)
    (local / "zarr.json").write_bytes(get(f"{url}/2/zarr.json"))
    shard = get(f"{url}/2/c/0/0")
    assert shard is not None, url
    (local / "c/0/0").write_bytes(shard)
    return np.asarray(zarr.open_array(str(local), mode="r")[:])


def fetch_841(short: str) -> None:
    out = SEGMENTS / f"0841-{short}"
    if (out / "info.json").exists():
        return
    base = f"{S3}PHerc0841/segments/{SHEETS_841[short]}"
    url = f"{base}/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr"
    shape = json.loads(get(f"{url}/0/.zarray"))["shape"]

    def label(kind):
        a = read_label_841(f"{base}/ink-labels/2.403um-volume-20260319124803/20260918/{kind}.zarr")
        yi, xi = (np.arange(n) * m // n for n, m in zip(shape[1:], a.shape))      # nearest neighbour, same mesh
        return a[yi][:, xi] > 0

    ink, sup = label("inklabels"), label("supervision")
    info = {"role": "test", "scroll": "0841", "source": url, "layers": "forward"}
    write_segment(out, read_tiles(url, grow(tiles_with(sup))), shape, ink & sup, sup, info)


def fetch_1447(sheet: str) -> None:
    out = SEGMENTS / f"1447-{sheet}"
    if (out / "info.json").exists():
        return
    base = SURFACES_1447 + sheet
    with ThreadPoolExecutor(6) as pool:
        layers = list(pool.map(lambda i: tifffile.imread(io.BytesIO(get(f"{base}/layers/{i:02d}.tif"))), range(24)))
    vol = np.stack(layers)[::-1]                                  # these renders start on the blank side

    def png(name):
        return np.asarray(Image.open(io.BytesIO(get(f"{base}/labels/{name}.png"))).convert("L"))

    sup = (png("mask") > 0) & (vol[11] > 0)                       # layer 12 of the original order
    ink = (png("inklabels") > 127) & sup
    blocks = ((y, x, vol[:, y:y + TILE, x:x + TILE]) for y, x in np.argwhere(tiles_with(vol[11] > 0)) * TILE)
    write_segment(out, blocks, vol.shape, ink, sup,
                  {"role": "test", "scroll": "1447", "source": base, "layers": "reversed"})


def fetch_fresh() -> None:
    """The three windows of the OneSheet Bench on scrolls we had never used. Its layers are already in the readers' order."""
    zip_file = ROOT / "onesheet" / "onesheet-bench.zip"
    if not zip_file.exists():
        zip_file.parent.mkdir(parents=True, exist_ok=True)
        zip_file.write_bytes(get(BENCH))
    assert hashlib.sha256(zip_file.read_bytes()).hexdigest() == BENCH_SHA256
    with zipfile.ZipFile(zip_file) as z:
        def array(kind, sid):
            return np.load(io.BytesIO(z.read(f"onesheet-bench/data/bench/{kind}/{sid}.npy")), allow_pickle=False)

        for case in json.loads(z.read("onesheet-bench/data/bench/cases.json")):
            out = SEGMENTS / f"{case['scroll']}-{case['sid']}"
            if case["scroll"] not in ("0306B", "0846B") or (out / "info.json").exists():
                continue
            vol, label = array("ct", case["sid"]), array("labels", case["sid"])          # 0 ignored, 1 blank, 2 ink
            blocks = ((y, x, vol[:, y:y + TILE, x:x + TILE]) for y in range(0, vol.shape[1], TILE) for x in range(0, vol.shape[2], TILE))
            write_segment(out, blocks, vol.shape, label == 2, label > 0,
                          {"role": "fresh", "scroll": case["scroll"], "source": case["source"], "layers": "forward"})


def fetch_winner(name: str) -> None:
    out = SEGMENTS / name
    if (out / "info.json").exists():
        return
    url = S3 + WINNERS[name]
    shape = json.loads(get(f"{url}/0/.zarray"))["shape"]
    papyrus = np.zeros(shape[1:], bool)

    def blocks():
        for y, x, b in read_tiles(url, np.ones((-(-shape[1] // TILE), -(-shape[2] // TILE)), bool)):
            part = papyrus[y:y + TILE, x:x + TILE]
            part[:] = b[shape[0] // 2, :part.shape[0], :part.shape[1]] > 0
            yield y, x, b

    vol = list(blocks())
    write_segment(out, vol, shape, np.zeros_like(papyrus), papyrus,
                  {"role": "extra", "scroll": name[:4], "source": url, "layers": "forward"})


def main(roles) -> None:
    if not (ROOT / "reader-v2-labels").exists() and set(roles) & {"train", "val"}:
        ROOT.mkdir(exist_ok=True)
        tar = ROOT / "labels.tar"
        if not tar.exists():
            tar.write_bytes(get(LABELS + "reader-v2-dense-native-labels.tar"))
        with tarfile.open(tar) as t:
            t.extractall(ROOT, filter="data")
    jobs = []
    for role in ("val", "train"):
        if role in roles:
            jobs += [(r["segment"], fetch_labelled, (r, role)) for r in labelled_sheets(role)]
    if "test" in roles:
        jobs += [(f"0841-{s}", fetch_841, (s,)) for s in SHEETS_841] + [(f"1447-{s}", fetch_1447, (s,)) for s in ("w058", "w060")]
    if "fresh" in roles:
        jobs += [("OneSheet Bench", fetch_fresh, ())]
    if "extra" in roles:
        jobs += [(n, fetch_winner, (n,)) for n in WINNERS]
    for name, fn, args in jobs:
        t0 = time.time()
        fn(*args)
        print(f"{name}  ready in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "train", "test", "extra"])
