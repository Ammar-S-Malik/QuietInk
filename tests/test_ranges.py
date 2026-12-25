import numpy as np
import pytest

from quietink import ranges
from quietink.score import metrics


def test_the_unshuffled_value_matches_the_scorer():
    rng = np.random.default_rng(0)
    ink, sup = rng.random((600, 700)) < 0.3, rng.random((600, 700)) < 0.8
    prob = np.clip(0.4 * rng.random(ink.shape) + 0.3 * ink + 0.1, 0, 1).astype(np.float32)
    h = ranges.histograms(prob, ink, sup)
    assert len(h) == 9 and h.sum() == sup.sum() and h[:, 1].sum() == (ink & sup).sum()
    assert ranges.false_ink(h.sum(0)[None])[0] == pytest.approx(metrics(prob, ink, sup)["false_ink"], abs=0.003)
