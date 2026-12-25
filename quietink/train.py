"""Fine-tune Argus V3 (or another start, see --init) on a mix of written fronts and blank backs.

    python -m quietink.train --out runs/b25-protect --backs 0.25 --protect 1

Every batch has 8 patches: some fronts, plus the backs of the first few of them. A frozen copy of the starting model
reads the same fronts, and we are penalised wherever labelled ink scores lower than the copy gives it.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Segment, list_segments, normalise, to_back
from .model import DEPTH, forward_small, load_model, save_like
from .score import metrics, predict


NO_BACKS_FROM = ("0172",)       # its ink can still be read from behind (docs/protocol.md)


def backs_in_step(step: int, share: float, batch: int) -> int:
    """Whole backs per batch that add up to `share` over time (10% of 8 is 0.8 a step: 0, 1, 1, 1, 1, ...)."""
    per = share * batch
    return math.floor((step + 1) * per + 1e-9) - math.floor(step * per + 1e-9)


class Batches:
    """Batch `step` depends only on (seed, step), so runs are repeatable whatever the thread timing."""

    def __init__(self, segments: list[Segment], *, batch, patch, backs, seed):
        for s in segments:
            assert not s.is_test, f"{s.name} is a test sheet"
        self.by_scroll: dict[str, list] = {}
        for s in segments:
            self.by_scroll.setdefault(s.scroll, []).append((s, s.centres()))
        self.scrolls = sorted(self.by_scroll)
        self.batch, self.patch, self.backs, self.seed = batch, patch, backs, seed

    def __call__(self, step: int):
        rng = np.random.default_rng([self.seed, step])
        n_back = backs_in_step(step, self.backs, self.batch)
        n_front = self.batch - n_back
        scrolls = np.concatenate([rng.permutation(self.scrolls) for _ in range(self.batch // len(self.scrolls) + 1)])
        fronts, backs = [], []
        for i in range(n_front):
            sheets = self.by_scroll[scrolls[i]]
            seg, centres = sheets[rng.integers(len(sheets))]
            y, x = centres[rng.integers(len(centres))] + rng.integers(-4, 5, 2) - self.patch // 2
            shift = int(rng.integers(-2, 3))
            img, ink, sup = seg.crop(int(y), int(x), self.patch, shift)
            fronts.append(self._augment(img, ink, sup, rng))
            if i < n_back:
                back = to_back(img)
                papyrus = back[back.shape[0] // 2] > 0
                backs.append(self._augment(back, np.zeros_like(papyrus), papyrus, rng))
        img, ink, sup = zip(*(fronts + backs))
        return (torch.from_numpy(np.stack(img))[:, None], torch.from_numpy(np.stack(ink))[:, None],
                torch.from_numpy(np.stack(sup))[:, None], n_front)

    def free_backs(self, step: int, n: int):
        """Backs for the second attempt: from places of their own and as far from the ink as the saved layers go.

        In the stored order the ink sits near the last-layer face of the sheet, so the furthest window starts at layer 0.
        They have their own random numbers, so the fronts of a step do not change.
        """
        rng = np.random.default_rng([self.seed, step, 1])
        backs = []
        for scroll in rng.permutation([s for s in self.scrolls if s not in NO_BACKS_FROM])[:n]:
            sheets = self.by_scroll[scroll]
            seg, centres = sheets[rng.integers(len(sheets))]
            y, x = centres[rng.integers(len(centres))] + rng.integers(-4, 5, 2) - self.patch // 2
            middle = (seg.vol.shape[0] - DEPTH) // 2
            back = to_back(seg.crop(int(y), int(x), self.patch, int(rng.integers(3)) - middle)[0])      # starts at layer 0, 1 or 2
            papyrus = back[back.shape[0] // 2] > 0
            backs.append(self._augment(back, np.zeros_like(papyrus), papyrus, rng))
        img, _, sup = zip(*backs)
        return torch.from_numpy(np.stack(img))[:, None], torch.from_numpy(np.stack(sup))[:, None]

    @staticmethod
    def _augment(img, ink, sup, rng):
        k, mirror = int(rng.integers(4)), rng.random() < 0.5
        out = []
        for a in (normalise(img), ink.astype(np.float32), sup.astype(np.float32)):
            a = np.rot90(a, k, (-2, -1))
            out.append(np.ascontiguousarray(a[..., ::-1] if mirror else a))
        if rng.random() < 0.8:
            out[0] = out[0] * np.float32(1 + 0.15 * rng.standard_normal()) + np.float32(0.15 * rng.standard_normal())
        if rng.random() < 0.5:
            out[0] = out[0] + 0.1 * rng.standard_normal(out[0].shape, dtype=np.float32)
        return out


def ink_loss(logit, ink, sup, smooth=0.5):
    """The recipe behind Reader V3 and Argus V3: BCE with label smoothing 0.5, plus Dice over the batch."""
    bce = F.binary_cross_entropy_with_logits(logit, ink * (1 - smooth) + smooth / 2, reduction="none")
    p = torch.sigmoid(logit) * sup
    dice = 1 - (2 * (p * ink).sum() + 1) / (p.sum() + (ink * sup).sum() + 1)
    return (bce * sup).sum() / sup.sum().clamp(min=1) + dice


def back_loss(logit, sup, smooth=0.5):
    """The cross-entropy half of `ink_loss` for patches without ink."""
    bce = F.binary_cross_entropy_with_logits(logit, torch.full_like(logit, smooth / 2), reduction="none")
    return (bce * sup).sum() / sup.sum().clamp(min=1)


def protect_loss(logit, frozen, ink, sup):
    """How far labelled ink has dropped below the frozen copy's score. Scoring higher costs nothing."""
    m = ink * sup
    return (F.relu(frozen - logit) * m).sum() / m.sum().clamp(min=1)


def stream(make, first, last, workers=6, ahead=12):
    with ThreadPoolExecutor(workers) as pool:
        waiting = [pool.submit(make, s) for s in range(first, min(first + ahead, last))]
        for s in range(first, last):
            batch = waiting.pop(0).result()
            if s + ahead < last:
                waiting.append(pool.submit(make, s + ahead))
            yield s, batch


def validate(model, segments, patch) -> dict:
    """`back_at_level`: share of the blank side above the front's 80% level. Shown for interest only: we train on it."""
    out = {}
    for s in segments:
        m = metrics(predict(model, s, patch=patch), s.ink, s.sup)
        back = predict(model, s, patch=patch, reverse=True)
        m["back_at_level"] = float((back[s.sup] >= m["level"]).mean())
        out[s.name] = m
    out["mean"] = {k: float(np.mean([m[k] for m in out.values()])) for k in m}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="weights/argus-v3.pth")
    p.add_argument("--backs", type=float, default=0.25, help="share of each batch that is blank backs (at most 0.5)")
    p.add_argument("--free-backs", type=int, default=0, help="backs added to every batch from other places, with their own loss")
    p.add_argument("--save-memory", action="store_true", help="same result, slower, in much less GPU memory")
    p.add_argument("--protect", type=float, default=1.0, help="weight of the front protection, 0 = off")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--check-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    assert 0 <= a.backs <= 0.5 and not (a.backs and a.free_backs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)            # never write over an earlier run
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True

    model = load_model(a.init).cuda()
    frozen = load_model(a.init).cuda().eval().requires_grad_(False) if a.protect else None
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.99, nesterov=True, weight_decay=3e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(i / a.steps, 1))))
    train, val = list_segments("train"), list_segments("val")
    batches = Batches(train, batch=a.batch, patch=a.patch, backs=a.backs, seed=a.seed)
    run = (lambda x: forward_small(model, x)) if a.save_memory else model
    make = (lambda s: (*batches(s), batches.free_backs(s, a.free_backs))) if a.free_backs else (lambda s: (*batches(s), None))
    print(f"{len(train)} training sheets, {len(val)} validation sheets", flush=True)

    log = open(out / "log.jsonl", "a")

    def record(**row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    t0 = time.time()
    for step, (img, ink, sup, n_front, free) in stream(make, 0, a.steps):
        model.train()
        img, ink, sup = (t.cuda(non_blocking=True) for t in (img, ink, sup))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = run(img)
        logit = logit.float()
        loss = base = ink_loss(logit, ink, sup)
        kept = torch.zeros((), device="cuda")
        if frozen is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                target = frozen(img[:n_front])
            kept = protect_loss(logit[:n_front], target.float(), ink[:n_front], sup[:n_front])
            loss = base + a.protect * kept
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step + 1}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if free:                                       # a second pass; the gradients add up
            img, sup = (t.cuda(non_blocking=True) for t in free)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = run(img)
            (back_loss(logit.float(), sup) * len(img) / n_front).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1
        if done % 25 == 0:
            record(step=done, ink_loss=round(base.item(), 4), protect_loss=round(kept.item(), 4),
                   seconds_per_step=round((time.time() - t0) / 25, 3), peak_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))
            t0 = time.time()
        if done % a.check_every == 0 or done == a.steps:
            save_like(model, a.init, out / f"step{done:05d}.pth", done, f"QuietInk {out.name}: {Path(a.init).stem} fine-tuned with "
                      f"{f'{a.free_backs} deep backs added to each batch' if a.free_backs else f'{a.backs:.0%} blank backs'}, front protection {a.protect:g}")
            if val:
                record(step=done, val=validate(model, val, a.patch))
            t0 = time.time()


if __name__ == "__main__":
    main()
