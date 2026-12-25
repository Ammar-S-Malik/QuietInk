# QuietInk

Does training an ink model on the blank backs of Herculaneum papyrus make it mark less false ink on the written side?

**Status: work in progress.** We hoped to build a quieter model this way. With one seed, no setting beat Argus V3 on the
validation sheets ([docs/gate2.md](docs/gate2.md)). We are repeating the main settings with more seeds for a
[study](docs/study.md). The rules are in [docs/protocol.md](docs/protocol.md), and our scoring reproduces the
[published baselines](docs/gate1.md).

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
- PHerc. 1447 test sheets: YoussefMoNader (CC BY-NC 4.0). Network, scans and PHerc. 841 labels: the Vesuvius Challenge.

Code: MIT.
