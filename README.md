# QuietInk

An ink-reading model for the Herculaneum scrolls that aims to stay quiet on blank papyrus and still show the letters.

**Status: work in progress. No results yet.** The rules we will judge it by are fixed in [docs/protocol.md](docs/protocol.md).

```bash
uv sync
uv run python -m quietink.fetch              # sheets and labels
uv run python -m quietink.train --out runs/b25-protect --backs 0.25 --protect 1
uv run python -m quietink.evaluate --role val argus-v3=weights/argus-v3.pth ours=runs/b25-protect/step01000.pth
uv run pytest                                # made-up data only
```

Training starts from [`argus-v3.pth`](https://huggingface.co/ruiconte/argus-v3), saved in `weights/`.

## Credits

- Training on blank backs: [broekzak](https://huggingface.co/broekzak/reader-v3-DR_SL_5050).
- Starting model and evaluation recipe: [Argus V3](https://github.com/ruiconte/ink-swarm) by ruiconte.
- Reader V3 and the training labels: Domenico Russo.
- PHerc. 1447 test sheets: YoussefMoNader (CC BY-NC 4.0). Network, scans and PHerc. 841 labels: the Vesuvius Challenge.

Code: MIT.
