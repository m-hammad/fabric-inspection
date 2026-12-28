"""The network: for every small area of a photo it answers "is this a fault?" and "which one?".

It has two halves. The first half (a MobileNetV2 that already learned to see from millions of
ordinary photos) turns the photo into feature maps that get smaller and more meaningful: 1/4, 1/8
and 1/16 of its size. The second half, written here, brings the coarse maps back up and mixes them
with the finer ones, so that the answer is both sensible and sharp.

Two choices come from the trap in the photos (most faults come from one factory each):

- Every answer depends only on the neighbourhood of its place. MobileNetV2 has no part that looks
  at the whole photo at once, unlike MobileNetV3 or a classifier with global pooling.
- "Where" and "what" are separate outputs. "Where" learns from fault and plain cloth of the SAME
  photo, so knowing the factory doesn't help it. "What" is only taught inside faults.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from fabric.finder.crops import STRIDE

MEAN = (0.485, 0.456, 0.406)  # the colours the first half was trained with
SPREAD = (0.229, 0.224, 0.225)


def block(channels: int) -> nn.Sequential:
    """Looks at the 3 x 3 neighbourhood per channel, then mixes the channels.

    Batch normalisation, not group normalisation: the latter averages over the whole photo, so
    every answer would know what the whole cloth looks like (a test caught this)."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
        nn.BatchNorm2d(channels),
        nn.Conv2d(channels, channels, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


class FaultFinder(nn.Module):
    def __init__(self, kinds: int, *, pretrained: bool = True, width: int = 64) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        layers = mobilenet_v2(weights=weights).features
        self.to_4, self.to_8, self.to_16 = layers[:4], layers[4:7], layers[7:14]
        self.side_4 = nn.Conv2d(24, width, 1)
        self.side_8 = nn.Conv2d(32, width, 1)
        self.side_16 = nn.Conv2d(96, width, 1)
        self.mix_16 = nn.Sequential(block(width), block(width))
        self.mix_8 = nn.Sequential(block(width), block(width))
        self.mix_4 = nn.Sequential(block(width), block(width))
        self.where = nn.Conv2d(width, 1, 1)
        self.what = nn.Conv2d(width, kinds, 1)
        # Most places are plain cloth. Starting from "probably not a fault" (1 in 50) saves the
        # first few hundred steps from learning just that.
        nn.init.constant_(self.where.bias, -3.9)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer(
            "spread", torch.tensor(SPREAD).view(1, 3, 1, 1) * 255, persistent=False
        )

        # The very first layers only find edges and spots of colour, and already know how to.
        # Leaving them as they are saves a third of the training time.
        for number in self.to_4.parameters():
            number.requires_grad_(False)

    def first_half(self) -> list[nn.Module]:
        return [self.to_4, self.to_8, self.to_16]

    def forward(self, photo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """photo: count x 3 x height x width, 0 to 255, sides divisible by 16.
        Returns raw scores at a quarter of the size: where (1 map) and what (1 map per kind)."""
        f4 = self.to_4((photo - self.mean) / self.spread)
        f8 = self.to_8(f4)
        f16 = self.to_16(f8)
        x = self.mix_16(self.side_16(f16))
        x = self.mix_8(self.side_8(f8) + F.interpolate(x, scale_factor=2.0, mode="nearest"))
        x = self.mix_4(self.side_4(f4) + F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return self.where(x), self.what(x)

    def train(self, mode: bool = True) -> FaultFinder:
        """The first half keeps its averages (batch normalisation) from the ordinary photos, so
        that it keeps seeing the way it learned to. Only the second half learns new ones."""
        super().train(mode)
        for half in self.first_half():
            half.eval()
        return self


class WithProbabilities(nn.Module):
    """What gets exported for the app: a photo of whole numbers in, full-size maps out."""

    def __init__(self, finder: FaultFinder) -> None:
        super().__init__()
        self.finder = finder

    def forward(self, photo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """photo: count x height x width x RGB. Returns the fault map and one map per kind."""
        where, what = self.finder(photo.permute(0, 3, 1, 2).float())
        up = {"scale_factor": float(STRIDE), "mode": "bilinear", "align_corners": False}
        fault = torch.sigmoid(F.interpolate(where, **up))[:, 0]
        names = F.interpolate(torch.softmax(what, dim=1), **up)
        return fault, names
