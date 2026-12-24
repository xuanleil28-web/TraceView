"""Inference-only definitions from TGIF Exp25A, 27, 41, 44, 48, 60."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from scipy.fft import dctn


def conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


class Net(nn.Module):
    def __init__(self, k):
        super().__init__()
        m = resnet34(weights=None)

        self.enc = nn.ModuleList(
            [
                nn.Sequential(m.conv1, m.bn1, m.relu),
                nn.Sequential(m.maxpool, m.layer1),
                m.layer2,
                m.layer3,
                m.layer4,
            ]
        )
        self.lat = nn.ModuleList(nn.Conv2d(i, 48, 1) for i in (64, 64, 128, 256, 512))
        self.dec = nn.ModuleList(conv(48, 48) for _ in range(4))
        self.head = nn.Conv2d(48, k, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if k == 3:
            self.head.bias.data[:2].fill_(-math.log(2))

    def forward(self, x):
        fs = []
        for block, l in zip(self.enc, self.lat):
            x = block(x)
            fs.append(l(x))
        z = fs.pop()
        for block, v in zip(self.dec, reversed(fs)):
            z = block(v + F.interpolate(z, scale_factor=2, mode="nearest"))
        return F.interpolate(
            self.head(z).float(), scale_factor=2, mode="bilinear", align_corners=False
        )


def norm(x):
    return (
        (
            (
                x.permute(0, 2, 3, 1).float() / 255
                - x.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)
            )
            / x.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        )
        .permute(0, 3, 1, 2)
        .contiguous(memory_format=torch.channels_last)
    )


class Trace(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i in range(7):
            layers.extend(
                [
                    nn.Conv2d(48 if i == 0 else 64, 64, 3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.SiLU(),
                ]
            )
        self.body = nn.Sequential(*layers, nn.Conv2d(64, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).float()
        x = ((x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)) / 8).clamp(-3, 3)
        return self.body(
            F.pixel_unshuffle(x, 4).contiguous(memory_format=torch.channels_last)
        ).float()


class Print(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = Trace().body[:-1]
        self.head = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).float()
        x = ((x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)) / 8).clamp(-3, 3)
        h = self.body(
            F.pixel_unshuffle(x, 4).contiguous(memory_format=torch.channels_last)
        )
        return self.head(h).float(), h


class Pool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, x, kind):
        p, a = self.layers(x).flatten(2).unbind(1)
        if kind == "avg":
            s = p.mean(1)
        elif kind == "top":
            s = p.topk(23).values.mean(1)
        else:
            s = (p * a.softmax(1)).sum(1)
        return s, p


def measure(x):
    # luminance high-frequency DCT zeros and block seam contrast
    g = np.rint(
        x[:, :, 0] * np.float32(0.299)
        + x[:, :, 1] * np.float32(0.587)
        + x[:, :, 2] * np.float32(0.114)
    )
    h, w = np.array(g.shape) // 8
    strips = []
    for y in [g, g.T]:
        d = np.abs(np.diff(y, axis=0))
        a = d[7::8].mean()
        b = (d[3::8].mean() + d[4::8].mean()) * 0.5
        strips.append(np.log((a + 0.1) / (b + 0.1)))
    z = []
    for off in [0, 3]:
        b = (
            g[off : off + (h - 1) * 8, off : off + (w - 1) * 8]
            .reshape(h - 1, 8, w - 1, 8)
            .transpose(0, 2, 1, 3)[::2, ::2]
        )
        f = np.abs(dctn(b, axes=(-2, -1), norm="ortho")[:, :, 4:, 4:])
        z.append(np.array([(f < t).mean() for t in [0.25, 0.5, 1.0, 2.0, 4.0]]))
    return [*strips, *(z[0] - z[1])]
