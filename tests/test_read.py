"""The one-command reader, on made-up data with a stand-in model."""
import numpy as np
import pytest
import torch
import zarr
from PIL import Image

from quietink import pictures, read


class Middle(torch.nn.Module):
    """Returns the fifth of the 17 layers, so the map must look like that layer."""

    def forward(self, x):
        return x[:, :, 4]


@pytest.fixture
def vol():
    """Not square, empty at the left, with a different bright box on layer 9 from the front and from the back."""
    v = np.random.default_rng(0).normal(100, 12, (28, 300, 420))
    v[9, 40:110, 80:200] += 60
    v[18, 180:260, 250:390] += 60
    v = v.clip(1, 255).astype(np.uint8)
    v[:, :, :30] = 0
    return v


def save(path, vol, group):
    if group:
        zarr.open_group(str(path), mode="w").create_array("0", data=vol)
    else:
        zarr.create_array(str(path), data=vol)
    return path


def run(monkeypatch, path, out, *extra):
    monkeypatch.setattr(read, "load_model", lambda path: Middle())
    read.main([str(path), "--model", "none.pth", "--out", str(out), "--device", "cpu", *extra])
    return np.asarray(Image.open(out))


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tta", ["1", "8"])
def test_pixels_land_in_place(tmp_path, monkeypatch, vol, group, reverse, tta):
    path = save(tmp_path / "v.zarr", vol, group)
    img = run(monkeypatch, path, tmp_path / "new/ink.png", "--tta", tta, "--npy", *["--reverse"] * reverse)
    prob = np.load(tmp_path / "new/ink.npy")
    assert img.dtype == np.uint8 and img.shape == prob.shape == vol.shape[1:]
    np.testing.assert_array_equal(img, pictures.grey(prob))
    front, back = (1 / (1 + np.exp(-(vol[z][:, 30:] - 100.0) / 12)) for z in (9, 18))      # what the stand-in answers
    right, wrong = (back, front) if reverse else (front, back)
    assert np.corrcoef(prob[:, 30:].ravel(), right.ravel())[0, 1] > 0.98
    assert np.corrcoef(prob[:, 30:].ravel(), wrong.ravel())[0, 1] < 0.2
    assert np.corrcoef(prob[:, 31:].ravel(), right[:, :-1].ravel())[0, 1] < 0.9             # one pixel off would show


def test_unusable_volumes_are_refused(tmp_path, vol):
    bad = {"17 layers": vol[:16], "uint8": vol.astype(np.uint16), "empty": np.zeros_like(vol)}
    for i, (message, v) in enumerate(bad.items()):
        with pytest.raises(SystemExit, match=message):
            read.Volume(save(tmp_path / f"{i}.zarr", v, False))
    zarr.open_group(str(tmp_path / "g.zarr"), mode="w")
    with pytest.raises(SystemExit, match="level '0'"):
        read.Volume(tmp_path / "g.zarr")
