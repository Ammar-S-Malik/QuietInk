# Protocol

Written on 24 December 2026, before any model of ours was trained.

## Question

Can an ink model be taught to stay quiet on blank papyrus, using reversed (blank-side) reads as free negatives, without
losing real letters?

## Headline number

False ink: the share of blank papyrus **on the written side** marked as ink, at the level where the model finds 80% of the
labelled ink. Lower is better. Dimming the whole map cannot improve it.

A quiet *reversed* read is not evidence for our model, because it is trained on reversed reads.

## Test sheets

PHerc. 841 w00, ag896 and ag405; PHerc. 1447 w058 and w060. They are never used for training or for choosing settings.
`quietink.evaluate` refuses to score one of our models on them until `frozen.json` lists its checksum. The public
baselines may be scored at any time, to check the scoring code.

## It counts as a win if all of these hold

1. Less false ink than Argus V3 on at least 4 of the 5 sheets.
2. AUC no more than 0.005 lower than Argus V3 on any sheet.
3. The same result across three training runs with different random seeds.
4. The letters look at least as clear side by side, at one fixed brightness setting.

If not, we publish the measurements as a study of what training on blank backs does.

## Choosing the setting

Validation sheets only: PHerc. 139 w050, PHerc. 9B 20250511200236, PHerc. 814 20250925212701. Argus V3 did not train on
them, but Reader V3, which it started from, did. Scores there are therefore flattering in absolute terms; we use them only
to compare settings.

Settings compared: 10%, 25% and 50% backs, with and without front protection, plus one run with no backs at all. That
control shows whether a change comes from the backs or just from more training.

## How the setting is picked

Added on 24 December 2026, after the first run had started but before any validation result existed. `quietink.choose` applies it.

1. Candidates are the six settings with backs, at each saved step (250, 500, 750, 1,000).
2. A candidate is out if its AUC is more than 0.005 below Argus V3 on any validation sheet.
3. Of the rest, the one with the lowest false ink, averaged over the three validation sheets, wins.
4. Gate 2 passes if the winner has less false ink than Argus V3 on average, and its letters look intact.

The no-backs control cannot be picked. If it does as well as the winner, the gain does not come from the backs, and we say so.
Three sheets and 24 candidates make the winner's validation score flattering; only the test sheets count as evidence.

The winner is then trained with seeds 0, 1 and 2 (seed 0 is the run we already have), stopped at the same step of the same
schedule. "The same result across three seeds" means that rules 1 and 2 hold for each seed on its own.

## The backup study

Added on 24 December 2026, after Gate 2 failed ([gate2.md](gate2.md)) and before any run with seed 1 or 2. The seed 0 results
were already known when this was written. The rules above are unchanged.

1. **Runs.** The no-backs control and the 10%, 25% and 50% settings, all with protection, are trained again with seeds 1 and 2.
   The unprotected settings keep one seed and are reported as such.
2. **Which step.** Step 1,000 of every run. No step is picked by its score.
3. **What is compared.** False ink averaged over the sheets, each setting minus the control with the same seed.
4. **What we may say.** "More" or "less" false ink only if all three seeds point the same way *and* the average difference is
   larger than the gap between the control's own best and worst seed. Otherwise: "no clear difference". Three seeds agreeing by
   chance alone is not rare (1 in 4), so even a clear result is modest evidence.
5. **Test sheets.** The 12 models are scored on the five test sheets once, all together, with the same eight passes as the
   baselines, after their checksums are frozen. Every score is published. Nothing is trained or changed afterwards.

## The second attempt

Added on 25 December 2026, after the study's validation and test results were known, and before any run described here. People on the
Vesuvius Challenge Discord pointed out weak spots in our recipe. brak (broekzak), who published the first blank-back models, warned
that backs of the same patch erase faint ink, and that a back read too close to the written face still contains the ink. The rules above
are unchanged. The five test sheets have been used, so they cannot decide anything here.

**What we measured first, on training sheets only.** Argus V3 takes most of its ink signal from the middle layers of its 17-layer
window. Our earlier backs were the same 17 layers reversed, so the ink sat in the middle of patches labelled "no ink". The saved scans
hold 28 to 33 layers, so a back can be moved 5 to 8 layers away from the ink, not all the way to the blank face. On PHerc. 172, Argus V3
still finds the ink from behind, wherever the window is.

1. **One recipe, no tuning.** Every batch has the same 8 fronts as the control, in the same order, plus 2 backs, which
   - come from randomly drawn places of their own, not from the fronts of that batch;
   - are read as far from the written face as the saved layers allow, moved back by 0 to 2 layers at random;
   - are never from PHerc. 172;
   - have their own loss (cross-entropy only), in which a back patch weighs as much as a front patch. Dice sees the fronts only.
   Front protection, learning rate, 1,000 steps and step 1,000 as the only step reported are as before.
2. **Control.** The no-backs runs we already have, seeds 0, 1 and 2. They saw exactly those fronts with exactly that loss.
3. **Fresh scrolls.** PHerc. 306B (two windows) and PHerc. 846B (one window) from the OneSheet Bench by praysimanjuntak. We never trained
   on them, chose anything on them or scored a model of ours on them. Windows are averaged within a scroll, then the two scrolls equally. Eight
   passes at 256 px, as before.
4. **Success** needs both: *less false ink* than the control by the study's rule (all three seeds the same way, and the average
   difference larger than the control's gap between seeds), and an average AUC no more than 0.005 below the control's on either scroll.
   Only if the three-seed average also beats Argus V3's false ink may we call it a better model.
5. **Once.** The three new models are frozen in `frozen2.json`, then scored once, together with the 12 earlier models and Argus V3. Every
   score is published. The five used test sheets are scored too, reported as already used.
6. **If it fails, we stop** and report it in the study.

Two details fixed on 25 December 2026, still before any new run. In the stored order the ink sits near the last-layer face of the
training sheets, so the window furthest from it starts at layer 0. That holds for the averages we looked at, not for every patch. And the
new runs recompute parts of the network to save GPU memory, which changes no gradient beyond rounding ([test](../tests/test_second.py)).

## The Reader V3 test

Added on 25 December 2026, after every result above was known, and before any run described here. The rules above are unchanged.

**Why.** All our models start from Argus V3, so the harm we saw with 50% backs might belong to that start. broekzak's published
`reader-v3-DR_SL_5050` starts from Reader V3 and scores worse than it on our sheets, but it has no matching control. This is a check of our finding,
not a third attempt at a better model.

1. **Runs.** Reader V3 trained further with no backs and with 50% backs, seeds 0, 1 and 2: six runs. Nothing is tuned.
2. **Recipe.** As close to broekzak's as we can get, from the settings stored in their checkpoint: 1,000 steps, batches of 8, learning rate 0.0015
   after 200 warm-up steps, 4 fronts plus the backs of those same 4, no front protection. The control sees 8 fronts.
3. **What still differs from theirs.** Our 16 training sheets from 6 scrolls instead of 99 segments from 8, patches of 256 px instead of 384, and our own
   augmentation. So this is not a copy of their model, and a result here is about the recipe, not about their checkpoint.
4. **Main result.** Step 1,000 of every run, on the five test sheets, eight passes at 256 px, judged by the study's rule: "more" or "less" false ink only if
   all three seeds point the same way and the average difference is larger than the control's gap between seeds. We used these sheets before, so this
   is not a fresh test. No setting was chosen by its score on them.
5. **Also reported.** AUC, the marks at a fixed cut-off of 0.5, and PHerc. 306B and 846B, used once before. These do not change the main result.
   The validation sheets are not used: Reader V3 trained on them.
6. **What we will say.** More false ink: the finding holds from a second start. No clear difference: we say the harm was seen from Argus V3
   only, and the README's advice is narrowed to that. Less false ink: we say the finding does not carry over, and the advice is changed.
7. **Once.** The six models are frozen in `frozen3.json`, then scored once. Every score is published, whichever way it goes.
