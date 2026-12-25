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
