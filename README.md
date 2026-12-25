# QuietInk

Does training an ink model on the blank backs of Herculaneum papyrus make it mark less false ink on the written side?

**No, not in any setting we tried.**

**If you train ink models:**

- **Don't make half of each batch blank backs if you care about the fainter ink.** In our runs that added false ink once the model had to
  find more than about half of the labelled ink. 10% to 25% brought no gain we could detect.
- **Don't judge a model by how quiet its blank side is.** Ours went quieter there without getting better on the written side.
- **Always train a copy without the backs for just as long.** Extra training alone changed the scores.

## The result

We trained Argus V3 further with 0%, 10%, 25% or 50% blank backs, three seeds each, and scored
the 12 models once on five test sheets:

| Backs in training | False ink on the written side | Difference from no backs |
|---|---|---|
| none | 26.3% | |
| 10% | 26.3% | no clear difference |
| 25% | 26.8% | +0.5 points, only just past our rule |
| 50% | 28.3% | +2.1 points, worse in all three seeds |

False ink is the share of blank papyrus marked as ink at the level that finds 80% of the labelled ink. Argus V3 itself scores 25.7%.
A second recipe followed advice from broekzak: backs from other places, read further from the ink, with their own loss. On two scrolls we had
never used it made no clear difference (9.7% false ink, control 9.8%, Argus V3 8.4%).

The blank side did go quiet, so a quiet back is not evidence of a better model.

## A cleaner map is not always a better one

![Two ink maps of the same papyrus, and the same maps compared at equal ink found](docs/pictures/trap.png)

PHerc. 1447 w060, in the window with the most labelled ink. On the right is broekzak's published proof of concept: Reader V3 trained further
with blank backs. Its map looks much cleaner (top). But it is more cautious about everything, faint ink included. Set both models to find 80% of
the sheet's labelled ink and the difference is gone (bottom): in this window both mark about 46% of the blank papyrus. Over the whole sheet the
model on the right marks a little more, 46% against 42%. It has no matching control, so this does not show that the backs caused it.

![False ink for every seed](docs/seeds.svg)

Read [the study](docs/study.md) for the pictures, every score and the limits. The [rules](docs/protocol.md) are dated and say what was
already known when each was written. Our scoring reproduces the [published baselines](docs/gate1.md).

```bash
uv sync
uv run python -m quietink.fetch              # sheets and labels
uv run python -m quietink.train --out runs/b25-protect --backs 0.25 --protect 1
uv run python -m quietink.evaluate --role val argus-v3=weights/argus-v3.pth ours=runs/b25-protect/step01000.pth
uv run python -m quietink.sweep              # every setting in the protocol, then a table
uv run python -m quietink.decide choose     # apply the rule in the protocol to those runs
uv run python -m quietink.sweep --seeds      # the main settings again with two more seeds
uv run python -m quietink.study              # compare them across seeds
uv run python -m quietink.checks --out checks.json argus-v3=weights/argus-v3.pth
uv run python -m quietink.fetch fresh        # the two new scrolls
uv run python -m quietink.second train       # the second recipe; then freeze, score, result
uv run pytest                                # made-up data only
uv sync --extra compare                      # only to score Reader V5 as well
```

Read any rendered surface volume (8-bit zarr, about 9 um) with one command. Add `--device cpu` if you have no NVIDIA GPU:

```bash
uv run python -m quietink.read sheet.zarr --model weights/argus-v3.pth --out ink.png
```

Training starts from [`argus-v3.pth`](https://huggingface.co/ruiconte/argus-v3), saved in `weights/`.

## Credits

- Training on blank backs: [broekzak](https://huggingface.co/broekzak/reader-v3-DR_SL_5050).
- Starting model and evaluation recipe: [Argus V3](https://github.com/ruiconte/ink-swarm) by ruiconte.
- Reader V3, the training labels and [Reader V5](https://github.com/DomRusso2/reader-v5) (comparison only, weights CC BY-NC 4.0): Domenico Russo.
- PHerc. 306B and 846B windows: the [OneSheet Bench](https://github.com/praysimanjuntak/onesheet) by praysimanjuntak, labels by vincentl065 (CC BY-NC 4.0).
- PHerc. 1447 test sheets: YoussefMoNader (CC BY-NC 4.0). Network, scans and PHerc. 841 labels: the Vesuvius Challenge.

Code: MIT. The pictures in `docs/pictures` are made from Vesuvius Challenge and PHerc. 1447 scans and are shared under CC BY-NC 4.0.
