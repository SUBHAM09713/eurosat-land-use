"""ResNet-18 for 3 or 13 input bands, and a streaming dataset over the memmap."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Patches(torch.utils.data.Dataset):
    def __init__(self, X, y, idx, bands, mu, sd, augment=False):
        self.X, self.y, self.idx, self.bands, self.augment = X, y, np.asarray(idx), list(bands), augment
        self.mu = torch.tensor(mu[self.bands]).view(-1, 1, 1)
        self.sd = torch.tensor(sd[self.bands]).view(-1, 1, 1)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(self.X[j, self.bands].astype(np.float32))
        x = (x - self.mu) / self.sd
        if self.augment:
            # overhead imagery has no "up": any flip or 90° rotation is a valid view
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))
        return x, int(self.y[j])


def resnet18(in_ch: int, n_cls: int = 10, pretrained: bool = True) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18 as tv
    m = tv(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if in_ch != 3:
        old = m.conv1.weight.data                       # (64, 3, 7, 7), RGB order
        new = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            # spread the pretrained filters: real RGB weights on the RGB bands, their mean elsewhere,
            # rescaled so the layer's output magnitude stays about the same
            w = old.mean(1, keepdim=True).repeat(1, in_ch, 1, 1)
            new.weight.copy_(w * 3 / in_ch)
        m.conv1 = new
    m.fc = nn.Linear(m.fc.in_features, n_cls)
    return m


def place_rgb_weights(model: nn.Module, rgb_bands_in_input: list[int], pretrained_rgb: torch.Tensor, in_ch: int):
    """Put the real R, G, B filters on the input channels that hold red, green and blue."""
    with torch.no_grad():
        w = model.conv1.weight
        for c, band in enumerate(rgb_bands_in_input):
            w[:, band] = pretrained_rgb[:, c] * 3 / in_ch
