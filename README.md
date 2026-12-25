# QuietInk

Does training an ink model on the blank backs of Herculaneum papyrus make it mark less false ink on the written side?

**No, not in any setting we tried.** With half of each batch blank backs it marked more, from both starting models we tried.

**If you train ink models:**

- **Don't make half of each batch blank backs if you care about the fainter ink.** That added false ink in all three seeds, whether we
  started from Argus V3 or from Reader V3. 10% to 25%, tried from Argus V3 only, brought no gain we could detect.
- **Don't judge a model by how quiet its blank side is if it was trained on backs.** Reading the layers in reverse (`--direction both` in the
  team's [ink tutorial](https://scrollprize.org/tutorial5)) helps to find the written side. It is no longer a fair check for false ink on such a model:
  ours went quieter there without getting better on the written side.
- **Always train a copy without the backs for just as long.** Extra training alone changed the scores, and made Reader V3 worse.

## The result

We trained Argus V3 further with 0%, 10%, 25% or 50% blank backs, three seeds each, and scored
the 12 models once on five test sheets:

| Backs in training | False ink on the written side | Difference from no backs |
|---|---|---|
| none | 26.3% | |
| 10% | 26.3% | no clear difference (-0.3 to +0.5) |
| 25% | 26.8% | +0.5 points (0.1 to 1.4), only just past our rule |
| 50% | 28.3% | **+2.1 points (1.0 to 3.3)**, worse in all three seeds |

False ink is the share of blank papyrus marked as ink at the level that finds 80% of the labelled ink. Argus V3 itself scores 25.7%.
The ranges in brackets are 95% intervals from redrawing blocks of papyrus. On two later scrolls 50% backs did worse again (+1.1 points, 0.2 to 1.7).
A second recipe followed advice from broekzak: backs from other places, read further from the ink, with their own loss. On two scrolls we had
never used it made no clear difference (9.7% false ink, control 9.8%, Argus V3 8.4%).

**The same from a second starting model.** We then trained Reader V3 further, with a recipe close to broekzak's, three seeds each:

| Backs in training, from Reader V3 | False ink, five test sheets | False ink, PHerc. 306B and 846B |
|---|---|---|
| none | 30.5% | 15.8% |
| 50% | 38.6%, **+8.0 points** (5.4 to 11.1) | 20.4%, **+4.7 points** (2.3 to 6.6) |

It was worse on every sheet in every seed. The ranges were added after the result was known. Three cautions:

- The copy without backs is itself worse than untouched Reader V3 (28.2% and 11.1%).
- Half backs leaves 4 written patches in a batch instead of 8, so part of the harm may come from seeing fewer of them.
- We had used these sheets before.

The blank side did go quiet, so a quiet back is not evidence of a better model.

![False ink for every seed](docs/seeds.svg)

## A cleaner map is not always a better one

Both pictures compare Reader V3 with broekzak's published proof of concept, the same model trained further with 50% blank backs. Top: the maps as
you would see them. Bottom: each map set to find 80% of the sheet's labelled ink. The window is the one with the most labelled ink, never picked by
how a map looks.

**PHerc. 1447 w060.** The map on the right looks much cleaner. It is more cautious about everything, faint ink included. At equal ink found the
advantage is gone: both mark about 46% of the blank papyrus in this window.

![PHerc. 1447 w060: two ink maps, and the same maps at equal ink found](docs/pictures/equal-ink/1447-w060.png)

**PHerc. 841 w00.** Here the two look alike, and the model trained on backs marks slightly more false ink.

![PHerc. 841 w00: two ink maps, and the same maps at equal ink found](docs/pictures/equal-ink/0841-w00.png)

[All five test sheets](docs/study.md#the-same-comparison-on-every-test-sheet). That model has no matching control, so this does not show that the backs caused it.
Our [own test from Reader V3](docs/study.md#the-same-test-from-a-second-starting-model) has one, but it is not a copy of that model.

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
uv run python -m quietink.ranges             # error ranges, from saved ink maps
uv run python -m quietink.checks --out checks.json argus-v3=weights/argus-v3.pth
uv run python -m quietink.fetch fresh        # the two new scrolls
uv run python -m quietink.second train       # the second recipe; then freeze, score, result
uv run python -m quietink.reader_test train  # the test from Reader V3; then freeze, score, result
uv run pytest                                # made-up data only
uv sync --extra compare                      # only to score Reader V5 as well
```

Read any rendered surface volume (8-bit zarr, about 9 um) with one command. Add `--device cpu` if you have no NVIDIA GPU:

```bash
uv run python -m quietink.read sheet.zarr --model weights/argus-v3.pth --out ink.png
```

Training starts from [`argus-v3.pth`](https://huggingface.co/ruiconte/argus-v3), saved in `weights/`. The last test starts from [`reader-v3.pth`](https://huggingface.co/domenicor046/reader-v3).
All 21 trained models are on [Hugging Face](https://huggingface.co/arsenics/quietink), for checking the result. None beats Argus V3, so do not use them to read scrolls.

## Credits

- Training on blank backs: [broekzak](https://huggingface.co/broekzak/reader-v3-DR_SL_5050).
- Starting model and evaluation recipe: [Argus V3](https://github.com/ruiconte/ink-swarm) by ruiconte.
- Reader V3, the training labels and [Reader V5](https://github.com/DomRusso2/reader-v5) (comparison only, weights CC BY-NC 4.0): Domenico Russo.
- PHerc. 306B and 846B windows: the [OneSheet Bench](https://github.com/praysimanjuntak/onesheet) by praysimanjuntak, labels by vincentl065 (CC BY-NC 4.0).
- PHerc. 1447 test sheets: YoussefMoNader (CC BY-NC 4.0). Network, scans and PHerc. 841 labels: the Vesuvius Challenge.

Code: MIT. The pictures in `docs/pictures` are made from Vesuvius Challenge and PHerc. 1447 scans and are shared under CC BY-NC 4.0.
