import json

import pytest

from quietink import evaluate, reader_test, second


@pytest.mark.parametrize("ours, says", [((0.33, 0.34, 0.32), "more false ink"), ((0.27, 0.27, 0.26), "less false ink"),
                                        ((0.33, 0.30, 0.32), "no clear difference"), ((0.305, 0.315, 0.295), "no clear difference")])
def test_the_rule_is_the_studys(ours, says):
    r = {f"backs00-seed{s}": {"a": {"false_ink": v}} for s, v in enumerate((0.30, 0.31, 0.29))}
    r |= {f"backs50-seed{s}": {"a": {"false_ink": v}} for s, v in enumerate(ours)}
    assert reader_test.judged(r, reader_test.plain)["says"] == says
    assert reader_test.judged(r, second.overall)["says"] == says


def test_only_frozen_models_reach_the_test_sheets(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "ROOT", tmp_path / "data")
    model = tmp_path / "m.pth"
    model.write_bytes(b"weights")
    assert not evaluate.allowed_on_test(model)
    (tmp_path / "frozen3.json").write_text(json.dumps({"sha256": [evaluate.hashlib.sha256(b"weights").hexdigest()]}))
    assert evaluate.allowed_on_test(model)
