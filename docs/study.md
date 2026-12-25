# What training on blank backs does to an ink model

**In short: blank backs did not make the written side quieter, in any setting we tried. With half of each batch blank backs, false
ink on the test sheets went up in all three seeds, by 2.1 points on average.** The same thing happened from a second starting model, Reader V3, by
8.0 points. The blank side did go quiet, so a quiet back is not evidence of a better model.

A second recipe, with backs from other places, read further from the ink and scored separately, made no clear difference
on two scrolls we had never used.

We set out to build a quieter ink model this way. No setting met the rules we had fixed beforehand ([gate2.md](gate2.md)), so this reports what we measured instead. The rules for the repeated
runs are in [protocol.md](protocol.md), under "The backup study".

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

- **Reversed backs with a matched control: unpublished, December 2026.** After our first results, a member of the Vesuvius Challenge
  Discord told us they had tried backs on their own 3D model against an equally trained control. AUC differed by 0.002, and false ink
  fell on one of four areas. That agrees with what we found.

We found no published test of reversed backs against ink labels. We searched Hugging Face, GitHub and the prize pages on
24 December 2026, not exhaustively.

## What we did

- Started from [Argus V3](https://huggingface.co/ruiconte/argus-v3) and trained for 1,000 steps on 16 labelled sheets.
- Made 0%, 10%, 25% or 50% of the patches blank backs.
- Ran each share of backs with and without front protection: a penalty wherever labelled ink scores lower than a frozen copy of
  Argus V3 gives it.
- Kept everything else the same. Settings are compared at the same random seed.
- Repeated the control and the three protected settings with two more seeds. The unprotected settings have one seed.

The 0% run is the control. Any change it shows comes from more training, not from backs. It was run with protection only.

## How we measured

**False ink** is the share of blank papyrus on the written side that is marked as ink, at the level where a model finds 80% of the
labelled ink. Lower is better, and dimming the whole map cannot improve it. **AUC** measures how well a model separates ink from
blank papyrus.

Our scoring reproduces the published figures for Argus V3 and Reader V3 on five test sheets ([gate1.md](gate1.md)).

## Results

### One seed, every setting

| Backs | Protection | False ink, written side | AUC | Blank side marked |
|---|---|---|---|---|
| Argus V3, no extra training | | 29.9% | 0.832 | not measured |
| 0% (control) | yes | 30.1% | 0.830 | 31.4% |
| 10% | yes | 31.2% | 0.828 | 29.5% |
| 10% | no | 33.0% | 0.818 | 24.7% |
| 25% | yes | 31.7% | 0.826 | 24.3% |
| 25% | no | 32.5% | 0.820 | 21.2% |
| 50% | yes | 31.4% | 0.823 | 21.9% |
| 50% | no | 34.9% | 0.808 | 15.7% |

Step 1,000 of every run, averaged over three validation sheets. "Blank side marked" uses each model's own 80% level. The scores
for each sheet are in [gate2.md](gate2.md).

![False ink on the written side and area marked on the blank side, by share of backs](backs.svg)

### Three seeds, protected settings

Step 1,000, averaged over the same three validation sheets. The first three columns are false ink for each seed.

| Backs | Seed 0 | Seed 1 | Seed 2 | Average difference from control | By our rule |
|---|---|---|---|---|---|
| 0% (control) | 30.1% | 30.9% | 29.6% | | |
| 10% | 31.2% | 29.8% | 31.0% | +0.4 points | no clear difference |
| 25% | 31.7% | 30.4% | 30.4% | +0.6 points | no clear difference |
| 50% | 31.4% | 30.7% | 31.0% | +0.8 points | no clear difference |

The control alone moves by 1.3 points between seeds, more than any average difference here. In every setting at least one seed
went the other way. The blank side is another matter. The area marked there was lower than the control's in every seed of every
setting: 31.4%, 30.8% and 30.0% for the control against 21.9%, 20.8% and 20.7% with 50% backs.

### The published blank-back model, scored against ink labels

broekzak's `reader-v3-DR_SL_5050` was trained for 1,000 steps from Reader V3 with half of each batch blank backs. On the five
test sheets, eight passes each:

| Sheet | Reader V3: false ink / AUC | With blank backs: false ink / AUC |
|---|---|---|
| PHerc. 841 w00 | 13.2% / 0.913 | 15.7% / 0.902 |
| PHerc. 841 ag896 | 33.8% / 0.821 | 33.2% / 0.831 |
| PHerc. 841 ag405 | 23.7% / 0.849 | 25.5% / 0.840 |
| PHerc. 1447 w058 | 28.1% / 0.856 | 29.0% / 0.845 |
| PHerc. 1447 w060 | 42.1% / 0.775 | 46.3% / 0.761 |
| **Average** | **28.2% / 0.843** | **29.9% / 0.836** |

It marks more false ink on four of the five sheets and slightly less on the fifth. There is no matching run without backs, and its author
told us it also saw more labels than Reader V3 (its model card says the same training set, and both checkpoints list the same 99 segments), so this cannot separate the backs from the rest of the extra training. The author described it as a proof of concept.

At a fixed cut-off of 0.5 the order flips: it marks 2.7% of the blank papyrus against 5.3%, and finds 35% of the labelled ink
against 47%. It is more cautious, so its cut-off has to drop further before it finds 80% of the ink.

It was made for 384 px patches and the table reads both models at 256 px. After its author questioned the result, we read both again
at 384 px, eight passes: 28.8% false ink for Reader V3 and 31.1% with blank backs, worse on the same four sheets. So the patch
size does not explain the gap.

### How sure are the differences?

Added on 25 December 2026, after the results were known. We cut every sheet into blocks of 256 px, drew blocks again with replacement 2,000 times, and
measured both sides of each comparison on the same draw (`quietink.ranges`). These are 95% ranges of the difference in false ink, in points, for the average of three seeds:

| Compared with the no-backs control | Five test sheets | PHerc. 306B and 846B |
|---|---|---|
| 10% backs | +0.0 (-0.3 to +0.5) | -0.5 (-0.7 to -0.0) |
| 25% backs | +0.5 (+0.1 to +1.4) | +0.1 (-0.2 to +0.4) |
| 50% backs | **+2.1 (+1.0 to +3.3)** | **+1.1 (+0.2 to +1.7)** |
| Second recipe | | -0.1 (-0.3 to +0.1) |
| 50% backs, starting from Reader V3 | **+8.1 (+5.4 to +11.1)** | **+4.7 (+2.3 to +6.6)** |

- 50% backs is the only setting whose range stays above zero on both sets of sheets, and it does so from both starting models. From Argus V3, most of it comes from PHerc. 1447 w060 (+4.7, +2.1 to +7.6) and
  PHerc. 841 ag896 (+3.1, -0.0 to +4.9).
- The [Reader V3 runs](#the-same-test-from-a-second-starting-model) were added to this check after their result was known. It reads maps saved with rounding, so it gives +8.1 where the scores
  give +8.0.
- The Reader V3 control against untouched Reader V3: +2.3 (-0.4 to +4.1) on the test sheets, which includes zero, and +4.7 (+1.3 to +6.0) on the two later scrolls.
- broekzak's published model against Reader V3: +1.8 (-0.3 to +4.0). The range includes zero, so on these sheets alone it is not clearly worse.
- The ranges cover which patches of papyrus were labelled. They do not cover new seeds, new scrolls or wrong labels, so they are too narrow for those. The
  rule about seeds above still decides what we call a difference: 10% backs on the two later scrolls did not pass it.

### The same comparison on every test sheet

Reader V3 and broekzak's published model, as in the README. Top: the maps at one fixed brightness. Bottom: each set to find 80% of the sheet's labelled
ink. White is ink found, orange is false ink, grey strokes are ink missed. The labels alone choose the window (`quietink.trap`).

**PHerc. 841 w00**

![PHerc. 841 w00](pictures/equal-ink/0841-w00.png)

**PHerc. 841 ag896**

![PHerc. 841 ag896](pictures/equal-ink/0841-ag896.png)

**PHerc. 841 ag405**

![PHerc. 841 ag405](pictures/equal-ink/0841-ag405.png)

**PHerc. 1447 w058**

![PHerc. 1447 w058](pictures/equal-ink/1447-w058.png)

**PHerc. 1447 w060**

![PHerc. 1447 w060](pictures/equal-ink/1447-w060.png)

### For reference: Reader V5

Reader V5 came out on 22 December 2026. Its README does not mention training on reversed backs. On the
same five sheets with eight passes it averages 22.9% false ink and 0.867 AUC, against 25.7% and 0.853 for Argus V3. It is much
lower on three sheets (w00 7.2% against 11.5%, w058 20.1% against 25.3%, w060 33.6% against 39.8%), level on ag405 (21.1%
against 21.0%) and higher on ag896 (32.6% against 31.0%). Anyone who wants the quieter model today should start there.

### Our models on the test sheets

The 12 protected models, frozen first (checksums in [frozen.json](../frozen.json)), then scored once with eight passes. Averages
over the five sheets:

| Backs | Seed 0 | Seed 1 | Seed 2 | Average difference from control | By our rule |
|---|---|---|---|---|---|
| 0% (control) | 26.5% | 26.3% | 26.0% | | |
| 10% | 26.3% | 26.7% | 25.8% | +0.0 points | no clear difference |
| 25% | 26.9% | 27.2% | 26.3% | +0.5 points | more false ink |
| 50% | 28.2% | 29.0% | 27.8% | +2.1 points | more false ink |

![False ink for every seed, on the validation and the test sheets](seeds.svg)

- **50% backs:** the increase is about five times the control's own gap between seeds (0.4 points). It shows on four of the five
  sheets; on w00 there is no real change.
- **25% backs:** this only just passes our rule (0.54 points against a gap of 0.42), and it did not pass on the validation sheets.
- **No model of ours beats Argus V3's average** (25.7%), including the control. The closest is one seed with 10% backs, at 25.8%.

Every score, as false ink / AUC:

| Model | 841 w00 | 841 ag896 | 841 ag405 | 1447 w058 | 1447 w060 | Average |
|---|---|---|---|---|---|---|
| Argus V3 | 11.5% / 0.924 | 31.0% / 0.837 | 21.0% / 0.854 | 25.3% / 0.860 | 39.8% / 0.791 | 25.7% / 0.853 |
| 0% backs, seed 0 | 11.9% / 0.924 | 30.4% / 0.837 | 21.5% / 0.859 | 26.0% / 0.856 | 42.5% / 0.783 | 26.5% / 0.852 |
| 0% backs, seed 1 | 12.3% / 0.919 | 30.1% / 0.839 | 20.9% / 0.861 | 26.0% / 0.857 | 42.0% / 0.783 | 26.3% / 0.852 |
| 0% backs, seed 2 | 12.5% / 0.920 | 29.7% / 0.839 | 21.3% / 0.855 | 25.5% / 0.857 | 41.3% / 0.789 | 26.0% / 0.852 |
| 10% backs, seed 0 | 12.0% / 0.923 | 29.4% / 0.839 | 21.3% / 0.856 | 25.7% / 0.859 | 43.0% / 0.782 | 26.3% / 0.852 |
| 10% backs, seed 1 | 11.9% / 0.923 | 31.3% / 0.836 | 21.3% / 0.854 | 26.6% / 0.853 | 42.5% / 0.782 | 26.7% / 0.850 |
| 10% backs, seed 2 | 11.9% / 0.923 | 28.8% / 0.843 | 20.6% / 0.858 | 25.3% / 0.860 | 42.5% / 0.784 | 25.8% / 0.853 |
| 25% backs, seed 0 | 12.1% / 0.924 | 31.1% / 0.834 | 21.8% / 0.853 | 25.1% / 0.855 | 44.2% / 0.780 | 26.9% / 0.849 |
| 25% backs, seed 1 | 12.1% / 0.925 | 32.6% / 0.832 | 21.5% / 0.851 | 26.1% / 0.855 | 43.8% / 0.778 | 27.2% / 0.848 |
| 25% backs, seed 2 | 11.8% / 0.923 | 30.0% / 0.837 | 21.2% / 0.853 | 26.1% / 0.855 | 42.5% / 0.782 | 26.3% / 0.850 |
| 50% backs, seed 0 | 11.3% / 0.925 | 32.9% / 0.829 | 22.0% / 0.848 | 27.6% / 0.847 | 47.1% / 0.768 | 28.2% / 0.843 |
| 50% backs, seed 1 | 12.9% / 0.922 | 34.7% / 0.824 | 23.4% / 0.844 | 27.3% / 0.849 | 46.7% / 0.771 | 29.0% / 0.842 |
| 50% backs, seed 2 | 11.9% / 0.922 | 32.0% / 0.833 | 22.4% / 0.846 | 26.6% / 0.850 | 46.0% / 0.771 | 27.8% / 0.844 |

### A second recipe, on two new scrolls

After the results above, broekzak told us two things to avoid: backs of the same letters that are in the batch, and backs read so close
to the written face that they still contain the ink. Our first recipe did both. We checked the second point on the training sheets.
On most sheets Argus V3 relies most on the middle layers of its window, and our reversed windows held those same layers.

We fixed new [rules](protocol.md), under "The second attempt", then trained three more seeds. Each batch had the control's 8 fronts plus
2 backs. The backs came from places of their own, were read 3 to 8 layers further from the ink, never came from PHerc. 172, and had their own loss.
The saved scans are too thin to reach the blank face itself.

The three models were frozen ([frozen2.json](../frozen2.json)) and scored once on PHerc. 306B and 846B from the
[OneSheet Bench](https://github.com/praysimanjuntak/onesheet), scrolls we had never used. Each scroll counts equally:

| Model | Seed 0 | Seed 1 | Seed 2 | Average difference from control | By our rule |
|---|---|---|---|---|---|
| Argus V3, no extra training | 8.4% | | | | |
| 0% (control) | 9.3% | 9.6% | 10.3% | | |
| **Second recipe** | 9.6% | 9.3% | 10.1% | -0.1 points | no clear difference |
| 10% | 9.1% | 9.7% | 9.0% | -0.5 points | no clear difference |
| 25% | 9.9% | 10.2% | 9.3% | +0.1 points | no clear difference |
| 50% | 9.7% | 12.6% | 10.4% | +1.1 points | more false ink |

- **The second recipe failed its test.** Two seeds went down and one went up, all by less than the control's own gap of 1.0 points. We stopped
  there, as the rules say.
- **It did no measurable harm either.** On the five test sheets, already used by then, it averages 26.2% false ink against 26.3% for the control.
- **Its validation sheets' blank sides went quieter again,** in all three seeds (30.2%, 29.0% and 28.3% marked, against 31.4%, 30.8% and 30.0%), with no gain
  on the written side.
- **50% backs did worse again,** in all three seeds, though most of the average comes from one of them.
- **None of our 15 models beats Argus V3 here,** the control included. Short further training made it slightly worse on new scrolls.

Every score, as false ink / AUC:

| Model | 306B ec_11 | 306B w074 | 846B z11 | Average |
|---|---|---|---|---|
| Argus V3 | 5.2% / 0.969 | 4.7% / 0.968 | 11.8% / 0.919 | 8.4% / 0.944 |
| 0% backs, seed 0 | 7.0% / 0.958 | 5.5% / 0.965 | 12.4% / 0.915 | 9.3% / 0.938 |
| 0% backs, seed 1 | 7.3% / 0.958 | 6.1% / 0.960 | 12.6% / 0.916 | 9.6% / 0.938 |
| 0% backs, seed 2 | 9.3% / 0.951 | 6.8% / 0.957 | 12.6% / 0.915 | 10.3% / 0.935 |
| Second recipe, seed 0 | 7.7% / 0.955 | 6.0% / 0.962 | 12.4% / 0.917 | 9.6% / 0.938 |
| Second recipe, seed 1 | 7.1% / 0.960 | 5.5% / 0.964 | 12.3% / 0.919 | 9.3% / 0.940 |
| Second recipe, seed 2 | 8.7% / 0.954 | 6.2% / 0.960 | 12.8% / 0.915 | 10.1% / 0.936 |
| 10% backs, seed 0 | 6.7% / 0.961 | 5.4% / 0.965 | 12.2% / 0.916 | 9.1% / 0.939 |
| 10% backs, seed 1 | 7.4% / 0.957 | 6.2% / 0.961 | 12.6% / 0.916 | 9.7% / 0.938 |
| 10% backs, seed 2 | 6.4% / 0.962 | 5.7% / 0.962 | 11.9% / 0.918 | 9.0% / 0.940 |
| 25% backs, seed 0 | 8.2% / 0.951 | 6.9% / 0.958 | 12.3% / 0.917 | 9.9% / 0.936 |
| 25% backs, seed 1 | 8.6% / 0.950 | 7.3% / 0.954 | 12.5% / 0.916 | 10.2% / 0.934 |
| 25% backs, seed 2 | 7.3% / 0.959 | 5.3% / 0.966 | 12.2% / 0.919 | 9.3% / 0.941 |
| 50% backs, seed 0 | 6.9% / 0.958 | 6.6% / 0.960 | 12.6% / 0.919 | 9.7% / 0.939 |
| 50% backs, seed 1 | 13.3% / 0.930 | 9.6% / 0.946 | 13.7% / 0.914 | 12.6% / 0.926 |
| 50% backs, seed 2 | 9.2% / 0.946 | 7.2% / 0.956 | 12.7% / 0.918 | 10.4% / 0.934 |

The second recipe on the five used test sheets:

| Model | 841 w00 | 841 ag896 | 841 ag405 | 1447 w058 | 1447 w060 | Average |
|---|---|---|---|---|---|---|
| Second recipe, seed 0 | 11.8% / 0.925 | 31.5% / 0.835 | 21.0% / 0.859 | 25.7% / 0.858 | 42.3% / 0.785 | 26.5% / 0.852 |
| Second recipe, seed 1 | 11.7% / 0.923 | 29.8% / 0.839 | 20.9% / 0.858 | 25.7% / 0.859 | 42.1% / 0.786 | 26.0% / 0.853 |
| Second recipe, seed 2 | 12.2% / 0.922 | 29.9% / 0.837 | 21.5% / 0.853 | 25.9% / 0.856 | 41.7% / 0.789 | 26.2% / 0.852 |

### The same test from a second starting model

Everything above that has a matching control starts from Argus V3, so the harm might have belonged to that start. We trained Reader V3 further,
with no backs and with 50% backs, three seeds each. The [rules](protocol.md), under "The Reader V3 test", were written before any of these runs. The recipe is as close to
broekzak's as we could get, but it is not a copy: other training sheets, 256 px patches and our own augmentation. The six models were frozen
([frozen3.json](../frozen3.json)), then scored once.

**It happened again, and by more.** False ink:

| Sheets | Backs | Seed 0 | Seed 1 | Seed 2 | Average | Average difference from control | By our rule |
|---|---|---|---|---|---|---|---|
| Five test sheets (main result) | 0% (control) | 31.2% | 28.7% | 31.6% | 30.5% | | |
| | 50% | 38.8% | 37.2% | 39.7% | 38.6% | **+8.0 points** | more false ink |
| PHerc. 306B and 846B | 0% (control) | 15.6% | 14.6% | 17.1% | 15.8% | | |
| | 50% | 19.8% | 20.9% | 20.6% | 20.4% | **+4.7 points** | more false ink |

- **Every sheet got worse in every seed,** on both sets, and AUC fell too. The differences on the test sheets are +7.5, +8.5 and +8.1 points, against a gap of
  2.9 points between the control's own seeds. On the two later scrolls they are +4.1, +6.4 and +3.4, against 2.6.
- **The control is itself worse than untouched Reader V3,** which scores 28.2% on the test sheets and 11.1% on the two later scrolls. This extra
  training did harm even without backs. The backs added more.
- **Half backs also means half the fronts.** A batch of 8 has 4 fronts instead of the control's 8. Some of the harm may come from seeing
  fewer written patches, not from the backs themselves. This test cannot tell the two apart.
- **These sheets were not fresh.** We had used all of them before. Nothing was chosen by its score on them.
- **It does not explain broekzak's published model.** This is about the recipe, on our training sheets.

Every score, as false ink / AUC. The five test sheets:

| Model | 841 w00 | 841 ag896 | 841 ag405 | 1447 w058 | 1447 w060 | Average |
|---|---|---|---|---|---|---|
| Reader V3 | 13.2% / 0.913 | 33.8% / 0.821 | 23.7% / 0.849 | 28.1% / 0.856 | 42.1% / 0.775 | 28.2% / 0.843 |
| 0% backs, seed 0 | 19.5% / 0.884 | 32.7% / 0.822 | 27.9% / 0.841 | 30.2% / 0.840 | 45.8% / 0.763 | 31.2% / 0.830 |
| 0% backs, seed 1 | 17.3% / 0.895 | 30.6% / 0.828 | 24.8% / 0.842 | 27.3% / 0.847 | 43.6% / 0.770 | 28.7% / 0.836 |
| 0% backs, seed 2 | 22.8% / 0.870 | 33.6% / 0.808 | 29.4% / 0.828 | 27.2% / 0.843 | 44.9% / 0.766 | 31.6% / 0.823 |
| 50% backs, seed 0 | 22.0% / 0.873 | 37.7% / 0.792 | 44.4% / 0.786 | 35.2% / 0.813 | 54.6% / 0.725 | 38.8% / 0.798 |
| 50% backs, seed 1 | 23.7% / 0.872 | 38.9% / 0.797 | 41.9% / 0.786 | 31.6% / 0.828 | 50.1% / 0.750 | 37.2% / 0.806 |
| 50% backs, seed 2 | 24.1% / 0.863 | 42.2% / 0.775 | 39.1% / 0.793 | 36.6% / 0.806 | 56.2% / 0.718 | 39.7% / 0.791 |

The two later scrolls, each counted equally:

| Model | 306B ec_11 | 306B w074 | 846B z11 | Average |
|---|---|---|---|---|
| Reader V3 | 8.5% / 0.956 | 7.5% / 0.955 | 14.2% / 0.904 | 11.1% / 0.930 |
| broekzak's published model | 11.1% / 0.947 | 9.0% / 0.950 | 20.9% / 0.881 | 15.5% / 0.915 |
| 0% backs, seed 0 | 18.9% / 0.899 | 12.1% / 0.932 | 15.8% / 0.899 | 15.6% / 0.907 |
| 0% backs, seed 1 | 16.4% / 0.915 | 10.7% / 0.937 | 15.6% / 0.901 | 14.6% / 0.914 |
| 0% backs, seed 2 | 21.0% / 0.894 | 14.6% / 0.919 | 16.5% / 0.893 | 17.1% / 0.900 |
| 50% backs, seed 0 | 21.9% / 0.870 | 15.0% / 0.916 | 21.1% / 0.876 | 19.8% / 0.885 |
| 50% backs, seed 1 | 24.3% / 0.875 | 15.7% / 0.905 | 21.9% / 0.874 | 20.9% / 0.882 |
| 50% backs, seed 2 | 24.2% / 0.874 | 18.9% / 0.901 | 19.6% / 0.886 | 20.6% / 0.887 |

At a fixed cut-off of 0.5, backs again make the model more cautious. It marks less blank papyrus and finds less of the ink:

| Model | Test sheets: blank marked | Test sheets: ink found | 306B and 846B: blank marked | 306B and 846B: ink found |
|---|---|---|---|---|
| 0% backs, seed 0 | 9.9% | 54.8% | 19.1% | 72.5% |
| 0% backs, seed 1 | 12.0% | 60.7% | 19.7% | 74.5% |
| 0% backs, seed 2 | 10.4% | 55.5% | 18.2% | 68.3% |
| 50% backs, seed 0 | 7.5% | 43.7% | 13.4% | 53.3% |
| 50% backs, seed 1 | 8.8% | 49.8% | 15.1% | 54.3% |
| 50% backs, seed 2 | 6.9% | 40.9% | 9.6% | 50.3% |

The rules said the validation sheets would not be used, because Reader V3 trained on them. The training script still scores them once at the end of a run.
Those scores played no part in the result: 35.9%, 37.1% and 37.8% false ink without backs, 40.7%, 38.2% and 39.2% with. The blank side went
quieter there again (34.5%, 33.9% and 38.0% marked without backs, 18.2%, 19.1% and 16.6% with).

### Could the labels be to blame?

After reading these results, broekzak suggested that a blank-back model may find real ink the labels miss, or that the labels may be thinner than
the strokes. We checked on the saved maps of the five test sheets. This check was not planned, and it covers the published models and the 0%, 50% and
second-recipe runs from Argus V3 (`python -m quietink.margins`).

**Thin labels** would put the false ink right beside the strokes. Leaving out all blank papyrus within 16 pixels (about 0.15 mm) of labelled
ink lowers every model's figure but keeps the gaps:

| Model | False ink, all blank papyrus | More than 16 px from labelled ink |
|---|---|---|
| Reader V3 | 28.2% | 23.0% |
| The same after training with backs | 30.1% | 25.0% |
| 0% backs, mean of 3 seeds | 26.3% | 20.7% |
| 50% backs, mean of 3 seeds | 28.3% | 22.7% |
| From Reader V3, 0% backs, mean of 3 seeds | 30.5% | 25.1% |
| From Reader V3, 50% backs, mean of 3 seeds | 38.6% | 34.0% |

**The backs hurt most when the model must find the fainter ink.** False ink at different shares of labelled ink found:

| Model | 35% found | 50% found | 65% found | 80% found |
|---|---|---|---|---|
| Reader V3 | 2.8% | 6.4% | 13.5% | 28.2% |
| The same after training with backs | 2.9% | 7.1% | 15.0% | 30.1% |
| 0% backs, mean of 3 seeds | 2.4% | 6.1% | 12.3% | 26.3% |
| 50% backs, mean of 3 seeds | 2.4% | 6.2% | 13.8% | 28.3% |
| From Reader V3, 0% backs, mean of 3 seeds | 3.5% | 7.6% | 15.3% | 30.5% |
| From Reader V3, 50% backs, mean of 3 seeds | 4.1% | 9.7% | 20.5% | 38.6% |

From Argus V3 the gap opens above about half of the ink. From Reader V3 it is already there at half. Those runs were added to both tables later, after
their result was known.

broekzak's model is indeed more conservative at a fixed cut-off. At 0.5 it marks half as much blank papyrus as Reader V3 (2.7% against 5.3%), but it
also finds less of the labelled ink (35% against 47%). **Ink missing from the labels** cannot be ruled out this way. It would count as false
ink here, and only someone looking at the marks can tell. The maps were saved with rounding, so a figure can differ slightly from the
tables above (30.1% here, 29.9% there).

### What it looks like

Each picture shows the window with the most labelled ink, at one fixed brightness. PHerc. 1447 w060, from left to right: labels,
Argus V3, then 0%, 10%, 25% and 50% backs, all seed 0.

![Labels, Argus V3 and our four settings on PHerc. 1447 w060](pictures/ours/1447-w060.png)

Our models look almost the same by eye. The published blank-back model does not. On the same sheet, from left to right: labels,
Reader V3, and the same model after training with backs.

![Labels, Reader V3 and the blank-back model on PHerc. 1447 w060](pictures/published/1447-w060.png)

The last map looks much cleaner, but the ink has faded along with the background. At the level that finds 80% of the labelled ink,
it marks more false ink than Reader V3 (46.3% against 42.1%). The other four sheets are in [pictures/](pictures).

## What it means

- **Backs did not reduce false ink on the written side.** No setting did so by our rule, on any set of sheets, in short training
  runs from Argus V3 or, with 50% backs, from Reader V3.
- **How the backs are made matters less than we hoped.** Fixing the likeliest flaws did not make them useful.
- **Half backs made it worse on the test sheets, from both starting models:** by 2.1 points from Argus V3 and by 8.0 from Reader V3. So the harm
  does not belong to one start. How much of it comes from the backs, and how much from halving the fronts, we cannot say. From Argus V3 the
  validation averages lean the same way but do not pass our rule. A quarter
  backs may do slight harm; one tenth made no difference we could detect.
- **Extra training is not free.** Reader V3 got worse from our extra training even without backs, so a run with backs needs a control trained for just as long.
- **A quiet back is not evidence of a better model.** Training on backs lowered the area marked on the validation sheets' blank
  sides in every seed, while the written side got no quieter. Models trained this way need to be scored against ink labels.
- **Compare maps at equal recall, not by eye.** A map can look cleaner because everything in it is dimmer.

This does not show that backs can never help. We tested three recipes, and the limits below matter.

## Limits

- Three seeds at most, and one for the unprotected settings. Small differences may be chance: three seeds agree by luck one
  time in four, and we made three comparisons on each set of sheets.
- We measured the blank side on the validation sheets only, not on the test sheets.
- In the first recipe the settings do not see identical fronts. Adding backs leaves fewer fronts in a batch and changes which crops are drawn.
  With 50% backs, there and in the Reader V3 test, a batch has 4 fronts instead of 8. Part of the harm may come from that. A control with 4 fronts and no backs is untested.
- In the first recipe and the Reader V3 test the backs share one Dice loss with the fronts, which weakens the push against false ink on the written side. The
  second recipe changed this together with the choice and depth of the backs, and used 2 backs in 10
  patches, a share that did little harm before, so it cannot show whether any one change helped.
- The second recipe's backs are only partly deeper. Backs read at the true blank face, from thicker scans, are untested.
- The two new scrolls are three windows, and their labels were partly made with the help of models.
- Not every back is a clean negative. On two training sheets of PHerc. 172, Argus V3 still finds the ink from behind (AUC 0.81 and
  0.84), so "no ink" is partly a wrong label there.
- "False ink" is only as good as the labels. Real ink that a label misses counts as false ink, which could punish a model that finds faint ink.
- Three validation sheets. Reader V3, which Argus V3 was built from, trained on them, so their scores are flattering, and further training may undo that advantage.
- Two starting models, and only no backs and 50% backs were tried from the second. Both are close relatives: Argus V3 was built from Reader V3.
- One training length, and one learning rate for each starting model. The Reader V3 runs used a higher rate and no front protection, so the size of the harm
  cannot be compared between the two starts.
- The Reader V3 test used sheets we had already used, and it is not a copy of broekzak's training.
- The published blank-back model was made for 384 px patches. The main table reads it, and Reader V3, at 256 px, as Argus V3's recipe does; at 384 px the gap remains.
- A quiet reversed read cannot be used to check a model that was trained on reversed reads. It has learned that answer.

## Credits

The idea: broekzak. Starting model and evaluation recipe: ruiconte. Reader V3, Reader V5 and the training labels: Domenico Russo.
PHerc. 1447 test sheets: YoussefMoNader. PHerc. 306B and 846B windows: the OneSheet Bench by praysimanjuntak, with labels by vincentl065. Scans and PHerc. 841 labels: the Vesuvius Challenge. The pictures here are made from that
material and are shared under CC BY-NC 4.0. The code is MIT.
