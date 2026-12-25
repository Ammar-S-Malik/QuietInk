"""The `vesuvius_unet_3d_stem_2d` network shared by ink_9um, Reader V3 and Argus V3.

A small 3D stem reads 17 layers and pools depth away (attention sum + max); a 2D residual U-Net does the rest.
Module names match the public checkpoints. The structure follows villa's `ink_detection` package (MIT) and
ruiconte/ink-swarm's `official.py` (MIT).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

DEPTH = 17
CHANNELS = (32, 64, 128, 256, 320, 320)
BLOCKS = (1, 3, 4, 6, 6, 6)


class ConvNormAct(nn.Module):
    def __init__(self, ci, co, k, stride=1, act=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, k, stride=stride, padding=k // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(co, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.conv1 = ConvNormAct(ci, co, 3, stride)
        self.conv2 = ConvNormAct(co, co, 3, act=False)
        pool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()
        self.skip = nn.Sequential(pool, ConvNormAct(ci, co, 1, act=False, bias=False)) if ci != co else pool
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class Stage(nn.Module):
    def __init__(self, ci, co, n, stride):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(co if i else ci, co, 1 if i else stride) for i in range(n)])

    def forward(self, x):
        return self.blocks(x)


class Encoder(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.stem = nn.Module()
        self.stem.convs = nn.ModuleList([ConvNormAct(cin, CHANNELS[0], 3)])
        prev = (CHANNELS[0],) + CHANNELS[:-1]
        self.stages = nn.ModuleList(
            [Stage(p, c, n, 2 if i else 1) for i, (p, c, n) in enumerate(zip(prev, CHANNELS, BLOCKS))])

    def forward(self, x):
        x = self.stem.convs[0](x)
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class DecoderStage(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.convs = nn.ModuleList([ConvNormAct(ci, co, 3)])

    def forward(self, x):
        return self.convs[0](x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        down = CHANNELS[::-1]
        self.transpconvs = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in zip(down, down[1:])])
        self.stages = nn.ModuleList([DecoderStage(2 * b, b) for b in down[1:]])

    def forward(self, skips):
        x = skips[-1]
        for up, stage, skip in zip(self.transpconvs, self.stages, skips[-2::-1]):
            x = stage(torch.cat([up(x), skip], 1))
        return x


class DepthFusion(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, True),
            nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, True))
        self.attention_logits = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        f = self.features(x)
        w = torch.softmax(self.attention_logits(f).float(), dim=2).to(f.dtype)
        return torch.cat([(f * w).sum(2), f.amax(2)], 1)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_encoder = Encoder(32)
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(CHANNELS[0], 1, 1)})

    def forward(self, x):
        return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))


class InkNet(nn.Module):
    """(B, 1, 17, H, W) normalised layers -> (B, 1, H, W) ink logits."""

    def __init__(self):
        super().__init__()
        self.depth_fusion = DepthFusion()
        self.network = UNet()

    def forward(self, x):
        return self.network(self.depth_fusion(x))


def forward_small(model: InkNet, x):
    """The same output and gradients as `model(x)` in much less memory: parts are recomputed on the way back."""
    def part(f, *a):
        return checkpoint(f, *a, use_reentrant=False)

    net = model.network
    x = part(net.shared_encoder.stem.convs[0], part(model.depth_fusion, x))
    skips = []
    for stage in net.shared_encoder.stages:
        x = part(stage, x)
        skips.append(x)
    return net.task_heads["ink"](part(lambda *s: net.shared_decoder(list(s)), *skips))


def _canonical(key: str) -> str:
    """Public checkpoints store every conv/norm twice; map the `all_modules.N` alias to its real name."""
    return key.replace(".all_modules.0.", ".conv.").replace(".all_modules.1.", ".norm.")


def load_model(path) -> InkNet:
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    model = InkNet()
    model.load_state_dict({k: v.float() for k, v in state.items() if ".all_modules." not in k}, strict=True)
    return model


def save_like(model: InkNet, template_path, out_path, step: int, description: str) -> None:
    """Write `model` in the exact key layout and config of `template_path`, so existing tools load it unchanged."""
    template = torch.load(template_path, map_location="cpu", weights_only=True)
    ours = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    config = dict(template["config"], description=description)
    torch.save({"model": {k: ours[_canonical(k)] for k in template["model"]}, "config": config, "step": step}, out_path)
