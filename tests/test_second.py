import numpy as np
import pytest
import torch
import torch.nn.functional as F

from quietink import train
from quietink.data import Segment, to_back, write_segment
from quietink.model import DEPTH, InkNet, forward_small


def sheet(folder, scroll, layers=31, size=512):
    """Every voxel holds its own layer number (plus one), so a patch shows which layers it was read from."""
    vol = np.broadcast_to(np.arange(1, layers + 1, dtype=np.uint8)[:, None, None], (layers, size, size))
    blocks = [(y, x, vol[:, y:y + 128, x:x + 128]) for y in range(0, size, 128) for x in range(0, size, 128)]
    sup = np.zeros((size, size), bool)
    sup[128:384, 128:384] = True
    write_segment(folder / scroll, blocks, vol.shape, np.zeros_like(sup), sup, {"role": "train", "scroll": scroll})
    return Segment(folder / scroll)


def test_free_backs_are_deep_blank_and_leave_the_fronts_alone(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(train, "to_back", lambda x: seen.append(x.copy()) or to_back(x))
    b = train.Batches([sheet(tmp_path, s) for s in ("0139", "0814", "0172")], batch=8, patch=64, backs=0, seed=0)
    before = b(3)
    for step in range(12):
        img, sup = b.free_backs(step, 2)
        assert img.shape == (2, 1, DEPTH, 64, 64) and sup.all()
    assert {int(s[0, 0, 0]) for s in seen} == {1, 2, 3}             # windows start at layer 0, 1 or 2 ...
    assert all((np.diff(s[:, 0, 0].astype(int)) == 1).all() for s in seen)      # ... and are turned round once, by to_back
    assert len(seen) == 24
    for x, y in zip(before[:3], b(3)[:3]):
        assert torch.equal(x, y)


def test_no_backs_from_the_scroll_that_shows_ink_from_behind(tmp_path):
    b = train.Batches([sheet(tmp_path, s) for s in ("0139", "0172")], batch=8, patch=64, backs=0, seed=0)
    assert all(len(b.free_backs(step, 2)[0]) == 1 for step in range(5))          # only one scroll is left to draw from


def test_back_loss_is_the_cross_entropy_part_of_the_front_loss():
    logit, sup = torch.randn(2, 1, 8, 8), (torch.rand(2, 1, 8, 8) < 0.7).float()
    bce = F.binary_cross_entropy_with_logits(logit, torch.full_like(logit, 0.25), reduction="none")
    assert train.back_loss(logit, sup) == pytest.approx(float((bce * sup).sum() / sup.sum()))


def test_saving_memory_changes_nothing():
    torch.manual_seed(0)
    model, x = InkNet().train(), torch.randn(1, 1, DEPTH, 64, 64)
    grads = []
    for run in (model, lambda v: forward_small(model, v)):
        model.zero_grad()
        out = run(x)
        out.square().mean().backward()
        grads.append((out.detach(), [p.grad.clone() for p in model.parameters()]))
    assert torch.allclose(grads[0][0], grads[1][0], atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(grads[0][1], grads[1][1]))


@pytest.mark.parametrize("ours, auc, argus, success, better", [
    ((0.20, 0.21, 0.19), 0.90, 0.25, True, True),          # clearly quieter than the control and than Argus V3
    ((0.20, 0.21, 0.19), 0.90, 0.15, True, False),         # quieter than the control only
    ((0.20, 0.21, 0.19), 0.89, 0.25, False, False),        # loses too much AUC
    ((0.20, 0.31, 0.19), 0.90, 0.25, False, False),        # one seed goes the other way
    ((0.295, 0.30, 0.285), 0.90, 0.25, False, False),      # smaller than the control's own spread
])
def test_second_attempt_follows_its_rules(ours, auc, argus, success, better):
    from quietink import second

    def model(v, a=0.90):       # the two windows of one scroll together count as much as the other scroll
        return {"0306B-a": {"false_ink": v - 0.1, "auc": a}, "0306B-b": {"false_ink": v + 0.1, "auc": a}, "0846B-c": {"false_ink": v, "auc": a}}

    r = {"argus-v3": model(argus)}
    for s, control in enumerate((0.30, 0.31, 0.29)):
        r |= {f"backs00-seed{s}": model(control), f"deep-backs-seed{s}": model(ours[s], auc)}
    out = second.result(r)
    assert (out["success"], out["better_model"]) == (success, better)
    assert out["false_ink"] == pytest.approx(sum(ours) / 3)
    assert "deep-backs-seed2" in second.table(r)
