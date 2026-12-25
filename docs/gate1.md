# Gate 1: does our scoring agree with the published numbers?

24 December 2026. Whole test sheets, 256 px tiles, eight turns and mirrors averaged. **Yes.** Every AUC is within
0.001 of the published value for Argus V3 and within 0.003 for Reader V3; every false-ink figure is within 0.2 percentage
points.

Each cell is ours / published. Published figures: [Argus V3 model card](https://huggingface.co/ruiconte/argus-v3).

| Sheet | Argus V3 AUC | Argus V3 false ink | Reader V3 AUC | Reader V3 false ink |
|---|---|---|---|---|
| PHerc. 841 w00 | 0.924 / 0.924 | 11.5% / 11.5% | 0.913 / 0.913 | 13.2% / 13.2% |
| PHerc. 841 ag896 | 0.837 / 0.837 | 31.0% / 31.0% | 0.821 / 0.820 | 33.8% / 33.8% |
| PHerc. 841 ag405 | 0.854 / 0.855 | 21.0% / 20.8% | 0.849 / 0.852 | 23.7% / 23.5% |
| PHerc. 1447 w058 | 0.860 / 0.860 | 25.3% / 25.4% | 0.856 / 0.856 | 28.1% / 28.1% |
| PHerc. 1447 w060 | 0.791 / 0.791 | 39.8% / 39.8% | 0.775 / 0.776 | 42.1% / 42.1% |

These are the numbers our own model has to beat. None of our models has been scored on these sheets.
