# What training on blank backs does to an ink model

**Draft, written before the results were in.** `[?]` marks a number still to be measured. This is the backup named in the plan:
it is what we publish if our model does not meet the rules in [protocol.md](protocol.md).

## The question

Ink sits on one face of a papyrus sheet. Read the scan layers in reverse and you see the other, blank face, so every pixel is a
free "no ink" example. [broekzak](https://huggingface.co/broekzak/reader-v3-DR_SL_5050) trained Reader V3 this way and the
blank side went quiet, but the author notes it was not evaluated against ink labels. We measure what happens to the **written**
side, where the letters are.

## What was already known

- **Reversed backs: broekzak, 30 November 2026.** The idea and the first two models. Papyrus marked as ink fell on both sides.
  The cards report how much was marked, not whether it was ink.
- **Ordinary blank patches: [ille255](https://huggingface.co/ille255/vesuvius-swin3d-ink-9um), December 2026.** A quarter of each
  batch was blank papyrus from the written side. The score on PHerc. 841 rose slightly (0.783 to 0.792), blank papyrus marked at the
  80% level did not improve (38.6% to 38.9%), and a score on other held-out sheets fell.
- **Hard negatives: [bedraggler](https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize), December 2026.** Far fewer false
  alarms on blank papyrus (81.2% down to 5.0%), with several changes made at once, so the share due to negatives is unknown.

We found no earlier test of reversed backs against ink labels. We searched Hugging Face, GitHub and the prize pages on
24 December 2026, not exhaustively.

## What we did

- Started from [Argus V3](https://huggingface.co/ruiconte/argus-v3) and trained for 1,000 steps on 16 labelled sheets.
- Made 0%, 10%, 25% or 50% of the patches blank backs.
- Ran each share of backs with and without front protection: a penalty wherever labelled ink scores lower than a frozen copy of
  Argus V3 gives it.
- Kept everything else the same, including the random seed.

The 0% run is the control. Any change it shows comes from more training, not from backs. It was run with protection only.

## How we measured

**False ink** is the share of blank papyrus on the written side that is marked as ink, at the level where a model finds 80% of the
labelled ink. Lower is better, and dimming the whole map cannot improve it. **AUC** measures how well a model separates ink from
blank papyrus.

Our scoring reproduces the published figures for Argus V3 and Reader V3 on five test sheets ([gate1.md](gate1.md)).

## Results

| Backs | Protection | False ink, written side | AUC | Blank side marked |
|---|---|---|---|---|
| Argus V3, no extra training | | [?] | [?] | [?] |
| 0% (control) | yes | [?] | [?] | [?] |
| 10% | yes / no | [?] | [?] | [?] |
| 25% | yes / no | [?] | [?] | [?] |
| 50% | yes / no | [?] | [?] | [?] |

Step 1,000 of every run, averaged over three validation sheets. "Blank side marked" uses each model's own 80% level.

Test sheets: [?]

## What it means

[?] To be written from the finished table, whichever way it points.

## Limits

- One random seed per setting. The control's own score moves between checkpoints by about as much as the settings differ, so small
  differences may be chance.
- The settings do not see identical fronts. Adding backs leaves fewer fronts in a batch and changes which crops are drawn.
- The backs share one Dice loss with the fronts, which weakens the push against false ink on the written side. Scoring fronts and
  backs separately might behave differently; we did not test it.
- Not every back is a clean negative. On two training sheets of PHerc. 172, Argus V3 still finds the ink from behind (AUC 0.81 and
  0.84), so "no ink" is partly a wrong label there.
- Three validation sheets. Reader V3, which Argus V3 was built from, trained on them, so their scores are flattering, and further training may undo that advantage.
- One starting model, one training length and one learning rate.
- A quiet reversed read cannot be used to check a model that was trained on reversed reads. It has learned that answer.

## Credits

The idea: broekzak. Starting model and evaluation recipe: ruiconte. Reader V3, Reader V5 and the training labels: Domenico Russo.
PHerc. 1447 test sheets: YoussefMoNader. Scans and PHerc. 841 labels: the Vesuvius Challenge (CC BY-NC 4.0).
