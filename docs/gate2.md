# Gate 2: does any setting beat Argus V3 on validation?

**No.** Decided on 24 December 2026 by the choice rule in [protocol.md](protocol.md), which was committed before any validation score existed.

- Every checkpoint trained with blank backs (24 of 24) loses more than 0.005 AUC on at least one validation sheet, so none can be picked.
- None of them has less false ink than Argus V3 either: 29.9% for Argus V3, 30.3% for the best of them (10% backs, protection on, step 500).
- The control, with no backs, keeps its AUC only at step 1000, where its false ink is 30.1%.

Our models never saw the test sheets.

## Every setting at step 1000

| backs | protection | mean false ink | mean AUC | blank side marked | 9B false ink | 139 false ink | 814 false ink | 9B AUC | 139 AUC | 814 AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Argus V3 | - | 29.9% | 0.8324 | - | 28.8% | 23.2% | 37.6% | 0.8326 | 0.8622 | 0.8024 |
| 0% | on | 30.1% | 0.8296 | 31.4% | 27.9% | 23.8% | 38.7% | 0.8317 | 0.8590 | 0.7981 |
| 10% | on | 31.2% | 0.8278 | 29.5% | 29.6% | 25.9% | 37.9% | 0.8311 | 0.8545 | 0.7978 |
| 10% | off | 33.0% | 0.8177 | 24.7% | 35.3% | 24.1% | 39.8% | 0.8035 | 0.8619 | 0.7876 |
| 25% | on | 31.7% | 0.8264 | 24.3% | 32.6% | 24.5% | 38.0% | 0.8197 | 0.8603 | 0.7990 |
| 25% | off | 32.5% | 0.8204 | 21.2% | 34.8% | 22.6% | 40.1% | 0.8028 | 0.8686 | 0.7898 |
| 50% | on | 31.4% | 0.8234 | 21.9% | 31.4% | 23.5% | 39.2% | 0.8218 | 0.8584 | 0.7900 |
| 50% | off | 34.9% | 0.8077 | 15.7% | 37.9% | 24.0% | 42.7% | 0.7896 | 0.8622 | 0.7713 |


One seed, three validation sheets, step 1000 only.
Blank side marked: share of the blank side above the front's 80% level. We train on it, so it is not evidence.
