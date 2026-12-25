"""Everything here runs on made-up data; nothing is downloaded."""
import json

import numpy as np
import pytest
import torch

from quietink import checks, compare, data, decide, evaluate, fetch, pictures, score, sweep, train
from quietink.model import InkNet, load_model, save_like


def made_up_sheet(folder, name, role="train", scroll="fake", size=640, seed=0):
    """Noisy papyrus with bright ink strokes on one face only (layers 8 to 10 of 28)."""
    rng = np.random.default_rng(seed)
    ink = np.zeros((size, size), bool)
    for x in range(60, size - 60, 110):
        ink[80:-80, x:x + 24] = True
    vol = rng.normal(100, 12, (28, size, size))
    vol[8:11] += 45 * ink
    sup = np.zeros_like(ink)
    sup[32:-32, 32:-32] = True
    vol = vol.clip(1, 255).astype(np.uint8)
    blocks = ((y, x, vol[:, y:y + 128, x:x + 128]) for y in range(0, size, 128) for x in range(0, size, 128))
    data.write_segment(folder / name, blocks, vol.shape, ink & sup, sup, {"role": role, "scroll": scroll})
    return data.Segment(folder / name), vol


@pytest.fixture
def sheet(tmp_path):
    return made_up_sheet(tmp_path, "s")


def test_normalise_matches_sorting_every_voxel():
    rng = np.random.default_rng(0)
    for x in (rng.normal(90, 25, (17, 64, 64)).clip(0, 255), rng.integers(0, 9, (3, 5, 7)), np.full((4, 4, 4), 7)):
        x = x.astype(np.uint8)
        f = np.clip(x.astype(np.float64), *np.percentile(x, (1, 99)))
        med = np.median(f)
        want = (f - med) / (np.median(np.abs(f - med)) * 1.4826 + 1e-3)
        np.testing.assert_allclose(data.normalise(x), want, rtol=1e-4, atol=1e-4)


def test_crop_layers_padding_and_reverse(sheet):
    seg, vol = sheet
    img, ink, _ = seg.crop(100, 40, 128, shift=1)
    np.testing.assert_array_equal(img, vol[6:23, 100:228, 40:168])
    np.testing.assert_array_equal(ink, seg.ink[100:228, 40:168])
    np.testing.assert_array_equal(seg.crop(100, 40, 128, reverse=True)[0], vol[::-1][5:22, 100:228, 40:168])
    corner, _, sup = seg.crop(-64, 600, 128)
    assert not corner[:, :64].any() and not corner[:, :, 40:].any() and not sup[:64].any()
    np.testing.assert_array_equal(corner[:, 64:, :40], vol[5:22, :64, 600:640])


def test_back_reverses_layers_and_turns_a_quarter():
    x = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    back = data.to_back(x)
    np.testing.assert_array_equal(back[0], np.rot90(x[1]))
    np.testing.assert_array_equal(np.rot90(back, -1, (1, 2))[::-1], x)


def test_metrics_on_known_answers():
    ink = np.zeros((10, 100), bool)
    ink[:5] = True
    sup = np.ones_like(ink)
    perfect = score.metrics(np.where(ink, 0.9, 0.1), ink, sup)
    assert perfect["auc"] == 1 and perfect["false_ink"] == 0 and perfect["bacc"] == 1
    assert score.metrics(np.full(ink.shape, 0.5), ink, sup)["auc"] == 0.5
    prob = np.random.default_rng(0).random((400, 400))
    big = np.zeros((400, 400), bool)
    big[:200] = True
    m = score.metrics(prob, big, np.ones_like(big))
    assert abs(m["auc"] - 0.5) < 0.01 and abs(m["false_ink"] - 0.8) < 0.01
    m2 = score.metrics(prob / 3, big, np.ones_like(big))        # merely dimming the map must not improve the headline
    assert m2["false_ink"] == pytest.approx(m["false_ink"], abs=1e-4) and m2["auc"] == m["auc"]


@pytest.mark.parametrize("tta", [1, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_predict_puts_every_pixel_back_where_it_came_from(sheet, tta, reverse):
    """A stand-in model that returns its middle layer must reproduce that layer's pattern in place."""
    seg, vol = sheet

    class Middle(torch.nn.Module):
        def forward(self, x):
            return x[:, :, 4]

    out = score.predict(Middle(), seg, tta=tta, reverse=reverse, device="cpu")
    layer = (vol[::-1] if reverse else vol)[9].astype(float)
    assert np.corrcoef(out[seg.sup], layer[seg.sup])[0, 1] > 0.9
    assert (out[seg.sup] > 0).all()


@pytest.mark.parametrize("passes", [1, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_reader_v5_keeps_place_and_layers(tmp_path, passes, reverse):
    """Same check for the Reader V5 route: a stand-in returns the middle of its 21 layers (layer 14 of 28)."""
    pytest.importorskip("reader_v5")
    seg, vol = made_up_sheet(tmp_path, "s")
    seg.sup[:300] = False                                      # a supervised part that starts away from the corner

    class Middle(torch.nn.Module):
        def forward(self, x):
            assert x.shape[1:] == (1, 21, 384, 384)
            return x[:, :, 10], x[:, :, 10]

    out = compare.predict_v5(Middle(), seg, passes=passes, reverse=reverse, device="cpu")
    layer = (vol[::-1] if reverse else vol)[14].astype(float)
    assert out.shape == seg.shape and np.corrcoef(out[seg.sup], layer[seg.sup])[0, 1] > 0.9
    assert not out[:50].any()                                  # far outside the supervised part nothing is read


def test_backs_per_step_add_up():
    for share in (0, 0.1, 0.25, 0.5):
        n = [train.backs_in_step(s, share, 8) for s in range(1000)]
        assert sum(n) == round(8000 * share) and max(n) - min(n) <= 1 and max(n) <= 4


def test_batches_are_repeatable_and_backs_are_blank(tmp_path):
    segs = [made_up_sheet(tmp_path, f"s{i}", scroll=str(i), seed=i)[0] for i in range(2)]
    make = train.Batches(segs, batch=8, patch=128, backs=0.25, seed=3)
    img, ink, sup, n_front = make(5)
    assert img.shape == (8, 1, 17, 128, 128) and n_front == 6
    assert ink[:6].any() and not ink[6:].any()
    assert sup[6:].mean() > 0.5                                # all papyrus on a back is supervised; off-sheet is not
    assert torch.equal(img, make(5)[0]) and not torch.equal(img, make(6)[0])


def test_training_refuses_test_sheets(tmp_path):
    seg, _ = made_up_sheet(tmp_path, "t", role="test", scroll="0841")
    with pytest.raises(AssertionError):
        train.Batches([seg], batch=8, patch=128, backs=0, seed=0)


def test_protection_only_punishes_lost_ink():
    frozen = torch.zeros(1, 1, 2, 2)
    ink = torch.tensor([[[[1.0, 1], [0, 0]]]])
    sup = torch.ones_like(ink)
    lost = torch.tensor([[[[-2.0, 0], [0, 0]]]])
    assert train.protect_loss(lost, frozen, ink, sup) == 1
    assert train.protect_loss(-lost, frozen, ink, sup) == 0
    background = torch.tensor([[[[0.0, 0], [-5, -5]]]])
    assert train.protect_loss(background, frozen, ink, sup) == 0


def test_checkpoint_keeps_the_public_layout(tmp_path):
    model = InkNet()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    template = dict(state)
    for k, v in state.items():                                 # public files hold conv/norm twice
        if "network.shared_" in k and ".conv." in k:
            template[k.replace(".conv.", ".all_modules.0.")] = v
        if "network.shared_" in k and ".norm." in k:
            template[k.replace(".norm.", ".all_modules.1.")] = v
    torch.save({"model": template, "config": {"mode": "flat"}, "step": 1}, tmp_path / "a.pth")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    save_like(model, tmp_path / "a.pth", tmp_path / "b.pth", 7, "ours")
    saved = torch.load(tmp_path / "b.pth", weights_only=True)
    assert list(saved["model"]) == list(template) and saved["step"] == 7 and saved["config"]["mode"] == "flat"
    for k, v in saved["model"].items():
        torch.testing.assert_close(v, template[k] + 1)
    for a, b in zip(load_model(tmp_path / "b.pth").parameters(), model.parameters()):
        assert torch.equal(a, b)


def test_only_frozen_models_reach_the_test_sheets(tmp_path):
    ours = tmp_path / "ours.pth"
    ours.write_bytes(b"weights")
    frozen = tmp_path / "frozen.json"
    assert not evaluate.allowed_on_test(ours, frozen)
    import hashlib
    frozen.write_text(json.dumps({"sha256": [hashlib.sha256(b"weights").hexdigest()]}))
    assert evaluate.allowed_on_test(ours, frozen)


def test_pictures_use_one_brightness_and_the_labels_choose_the_window():
    sup = np.ones((1000, 1500), bool)
    ink = np.zeros_like(sup)
    ink[600:900, 1100:1400] = True
    y, x = pictures.window(ink, sup, size=512)
    assert ink[y:y + 512, x:x + 512].sum() == ink.sum()
    assert pictures.grey(np.array([0, 0.25, 0.5, 0.75, 1])).tolist() == [0, 0, 127, 255, 255]
    flat = np.full(sup.shape, 0.5, np.float16)
    a, b = (np.asarray(pictures.sheet_picture(ink, sup, m, size=512)) for m in ({"a": flat}, {"a": flat, "b": flat + 0.25}))
    np.testing.assert_array_equal(b[pictures.BAR:, :a.shape[1]], a[pictures.BAR:])      # a brighter neighbour changes nothing


def test_sweep_covers_the_protocol_and_skips_finished_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "RUNS", tmp_path)
    started = []

    def pretend(cmd, check):
        out = tmp_path / cmd[cmd.index("--out") + 1]
        started.append(out.name)
        out.mkdir()
        (out / "step01000.pth").touch()
        (out / "log.jsonl").write_text(json.dumps(
            {"step": 1000, "val": {"mean": {"false_ink": 0.2, "auc": 0.9, "back_at_level": 0.1}}}) + "\n")

    monkeypatch.setattr(sweep.subprocess, "run", pretend)
    monkeypatch.setattr(sweep.table, "__defaults__", (tmp_path,))
    sweep.main([])
    assert sorted(started) == ["backs00-protect", "backs10-plain", "backs10-protect", "backs25-plain", "backs25-protect",
                               "backs50-plain", "backs50-protect"]
    sweep.main([])
    assert len(started) == 7 and "| backs25-protect | 1000 | 20.0% | 0.9000 | 10.0% |" in capsys.readouterr().out


def sheets(false_ink, auc=0.9, n=3):
    return {f"s{i}": {"false_ink": false_ink, "auc": auc} for i in range(n)}


def write_run(folder, name, backs, steps):
    (folder / name).mkdir()
    (folder / name / "args.json").write_text(json.dumps({"backs": backs}))
    lines = [{"step": 25, "ink_loss": 1}] + [{"step": s, "val": v | {"mean": {}}} for s, v in steps.items()]
    (folder / name / "log.jsonl").write_text("\n".join(map(json.dumps, lines)))


def test_choice_follows_the_protocol(tmp_path):
    base = sheets(0.30)
    lost_on_one = sheets(0.05) | {"s1": {"false_ink": 0.05, "auc": 0.894}}
    write_run(tmp_path, "control", 0.0, {250: sheets(0.10)})                   # best of all, but it may not be picked
    write_run(tmp_path, "a", 0.25, {250: sheets(0.25), 500: lost_on_one})
    write_run(tmp_path, "b", 0.10, {250: sheets(0.28), 500: sheets(0.20, 0.8951)})
    c = decide.choose(base, tmp_path)
    assert (c["winner"]["run"], c["winner"]["step"]) == ("b", 500) and c["gate2_numbers"]
    assert c["control"]["run"] == "control" and len(c["candidates"]) == 5
    assert not decide.choose(sheets(0.19), tmp_path)["gate2_numbers"]


def test_choice_refuses_a_baseline_scored_another_way(tmp_path):
    file = tmp_path / "scores.json"
    for tta, fine in ((1, True), (8, False)):
        file.write_text(json.dumps({"patch": 256, "tta": tta, "results": {"argus-v3": sheets(0.3)}}))
        if fine:
            assert decide.read_base(file) == sheets(0.3)
        else:
            with pytest.raises(AssertionError):
                decide.read_base(file)


def test_verdict_needs_four_sheets_auc_and_all_three_seeds():
    base = sheets(0.30, n=5)
    four = sheets(0.20, n=5) | {"s0": {"false_ink": 0.31, "auc": 0.9}}
    three = four | {"s1": {"false_ink": 0.31, "auc": 0.9}}
    dull = sheets(0.20, n=5) | {"s2": {"false_ink": 0.2, "auc": 0.89}}
    ok = {"argus-v3": base, "reader-v5": three, "seed0": four, "seed1": four, "seed2": four}
    assert decide.verdict(ok)["numbers_pass"]
    for bad in (three, dull):
        assert not decide.verdict(ok | {"seed2": bad})["numbers_pass"]
    assert not decide.verdict({k: ok[k] for k in ("argus-v3", "seed0", "seed1")})["numbers_pass"]


def test_freezing_happens_once_and_opens_the_test_sheets(tmp_path):
    (tmp_path / "a.pth").write_bytes(b"a")
    decide.freeze([tmp_path / "a.pth"], tmp_path / "frozen.json")
    assert evaluate.allowed_on_test(tmp_path / "a.pth", tmp_path / "frozen.json")
    with pytest.raises(SystemExit):
        decide.freeze([tmp_path / "a.pth"], tmp_path / "frozen.json")


def test_blank_area_keeps_its_distance_and_shuffling_keeps_the_layers(sheet):
    ink, sup = np.zeros((400, 600), bool), np.ones((400, 600), bool)
    ink[200:208, 96:104] = sup[:, 590:] = True
    sup[:, 590:] = False
    blank = checks.blank_area(ink, sup, clear=160)
    assert not blank[150:250, :200].any() and not blank[200, :250].any() and blank[0].any() and blank[200, 280:590].all() and not blank[:, 590:].any()
    seg, _ = sheet
    a, b = seg.crop(100, 100, 128)[0], checks.Shuffled(seg).crop(100, 100, 128)[0]
    assert not np.array_equal(a, b) and sorted(x.tobytes() for x in a) == sorted(x.tobytes() for x in b)


def test_block_choice_stays_on_the_sheet():
    has = np.zeros((20, 20), bool)
    has[3:15, 4:18] = True
    keep = fetch.pick_blocks(has, 3, np.random.default_rng(0))
    assert keep.any() and not (keep & ~has).any() and keep.sum() <= 3 * fetch.BLOCK ** 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_training_end_to_end(tmp_path, monkeypatch):
    """From random weights the real training loop must learn the made-up ink, and leave the back quiet."""
    monkeypatch.setattr(data, "SEGMENTS", tmp_path / "segments")
    made_up_sheet(tmp_path / "segments", "a", seed=1)
    val, _ = made_up_sheet(tmp_path / "segments", "b", role="val", seed=2)
    torch.manual_seed(0)
    torch.save({"model": InkNet().state_dict(), "config": {}, "step": 0}, tmp_path / "init.pth")
    train.main(["--out", str(tmp_path / "run"), "--init", str(tmp_path / "init.pth"), "--steps", "60", "--check-every", "60",
                "--warmup", "5", "--patch", "128", "--lr", "0.005", "--backs", "0.25", "--protect", "1"])
    rows = [json.loads(r) for r in (tmp_path / "run/log.jsonl").read_text().splitlines()]
    final = [r for r in rows if "val" in r][-1]["val"]["b"]
    assert final["auc"] > 0.95 and final["back_at_level"] < 0.2
    assert (tmp_path / "run/step00060.pth").exists()
