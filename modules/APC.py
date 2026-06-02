import torch
import torch.nn as nn
import torch.nn.functional as F

class APCNet(nn.Module):
    def __init__(self, in_channels, out_channels, pool_sizes=(1, 2, 3, 6)):
        super().__init__()

        inter_channels = in_channels // len(pool_sizes)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=pool_size),
                nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
                nn.ReLU(inplace=True)
            ) for pool_size in pool_sizes
        ])

        self.fusion = nn.Sequential(
            nn.Conv2d(inter_channels * len(pool_sizes) + in_channels, 
                      out_channels,
                      kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h, w = x.shape[2:]
        context_feature = [x]

        for branch in self.branches:
            feat = branch(x)
            feat = F.interpolate(feat, size=(h, w), mode='nearest')
            context_feature.append(feat)
        
        out = torch.cat(context_feature, dim=1)
        out = self.fusion(out)

        return out
