# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import torch
import torch.nn as nn

from .block import C2PSA, C3k2, SPPF
from .conv import Conv

__all__ = ("BypassCNN", "YOLO11sBypassCNN")


class BypassCNN(nn.Module):
    """Small CNN branch for aligned depth images."""

    def __init__(self, ch_in: int = 3, channel: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(ch_in, channel, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(channel, channel * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channel * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channel * 2, channel * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel * 2),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(channel * 2, channel * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channel * 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channel * 4, channel * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel * 4),
            nn.SiLU(inplace=True),
        )
        self.out_channels = [channel * 2, channel * 4]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        p2 = self.stage1(x)
        p3 = self.stage2(p2)
        return [p2, p3]


class YOLO11sBypassCNN(nn.Module):
    """YOLO11s-style CNN backbone branch for aligned depth images."""

    def __init__(self, ch_in: int = 1):
        super().__init__()
        self.uses_original_input = True
        self.stem = Conv(ch_in, 32, 3, 2)  # P1/2
        self.p2_down = Conv(32, 64, 3, 2)
        self.p2 = C3k2(64, 128, 1, False, 0.25)  # P2/4
        self.p3_down = Conv(128, 128, 3, 2)
        self.p3 = C3k2(128, 256, 1, False, 0.25)  # P3/8
        self.p4_down = Conv(256, 256, 3, 2)
        self.p4 = C3k2(256, 256, 1, True)  # P4/16
        self.p5_down = Conv(256, 512, 3, 2)
        self.p5 = C3k2(512, 512, 1, True)
        self.sppf = SPPF(512, 512, 5)
        self.c2psa = C2PSA(512, 512, 1)  # P5/32
        self.out_channels = [128, 256, 256, 512]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.shape[1] != self.stem.conv.in_channels:
            x = (
                x.mean(1, keepdim=True)
                if self.stem.conv.in_channels == 1
                else x[:, :1].repeat(1, self.stem.conv.in_channels, 1, 1)
            )
        x = self.stem(x)
        x = self.p2_down(x)
        p2 = self.p2(x)
        x = self.p3_down(p2)
        p3 = self.p3(x)
        x = self.p4_down(p3)
        p4 = self.p4(x)
        x = self.p5_down(p4)
        x = self.p5(x)
        x = self.sppf(x)
        p5 = self.c2psa(x)
        return [p2, p3, p4, p5]
