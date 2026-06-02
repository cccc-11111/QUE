import torch
import torch.nn as nn
import torch.nn.functional as F


class CONV(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CBR(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.CBR = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.CBR(x)


class CS(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=1):
        super().__init__()
        self.CS = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.CS(x)


class GFE(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.b_1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.b_2 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=5, stride=2, padding=2, bias=False),
            nn.ReLU(inplace=True),
        )
        self.b_3 = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.CS = CS(out_c * 3, out_c, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        f1 = self.b_1(x)
        f2 = F.interpolate(self.b_2(x), size=(h, w), mode="bilinear", align_corners=False)
        f3 = F.interpolate(self.b_3(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.CS(torch.cat([f1, f2, f3], dim=1))


class CCS(nn.Module):
    def __init__(self, in_c=2, out_c=1, kernel_size=1, **kwargs):
        super().__init__()
        self.CCS = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, bias=False),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.CCS(x)


class FCCA(nn.Module):
    def __init__(self, channels, reduction=16, pool_type="avg", **kwargs):
        super().__init__()
        hidden_channels = max(channels // reduction, 4)

        if pool_type == "avg":
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif pool_type == "max":
            self.pool = nn.AdaptiveMaxPool2d(1)
        else:
            raise ValueError("pool_type must be 'avg' or 'max'")

        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x):
        fc = self.fc(self.pool(x))
        weight = torch.sigmoid(fc) + F.softmax(fc, dim=1)
        return x * weight


class CA(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_weight = self.mlp(self.avg_pool(x))
        max_weight = self.mlp(self.max_pool(x))
        return x * self.sigmoid(avg_weight + max_weight)


class TAEM(nn.Module):
    """TAEM fusion block adapted for Ultralytics YAML inputs.

    The YAML parser passes channel counts as ``TAEM(rgb_channels, depth_channels, out_channels)``.
    Forward accepts either ``forward(rgb, depth)`` or ``forward([rgb, depth])`` and returns one
    fused feature map, matching the AFM slot used by the P2-P5 fusion model.
    """

    def __init__(self, rgb_channels, depth_channels=None, out_channels=None, reduction=16, use_residual=True):
        super().__init__()
        depth_channels = rgb_channels if depth_channels is None else depth_channels
        out_channels = rgb_channels if out_channels is None else out_channels

        self.use_residual = use_residual
        self.out_channels = out_channels
        self.rgb_proj = (
            CBR(rgb_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if rgb_channels != out_channels else nn.Identity()
        )
        self.depth_proj = (
            CBR(depth_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if depth_channels != out_channels else nn.Identity()
        )

        self.rgb_cbr = CBR(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.depth_cbr = CBR(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.rgb_cs = CS(out_channels, out_channels, kernel_size=1)
        self.depth_cs = CS(out_channels, out_channels, kernel_size=1)
        self.rgb_GFE = GFE(out_channels, out_channels)
        self.depth_GFE = GFE(out_channels, out_channels)

        self.rgb_ccs = CCS()
        self.fcca = FCCA(out_channels, reduction)
        self.depth_conv = CONV(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.ca = CA(out_channels, reduction)
        self.fuse_conv = CBR(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, rgb, depth=None):
        if depth is None:
            rgb, depth = rgb
        if rgb.shape[-2:] != depth.shape[-2:]:
            raise AssertionError(f"Input spatial shapes must match, but got {rgb.shape} and {depth.shape}")

        rgb = self.rgb_proj(rgb)
        depth = self.depth_proj(depth)

        rgb_cs = self.rgb_cs(self.rgb_cbr(rgb))
        depth_cs = self.depth_cs(self.depth_cbr(depth))

        depth_guide_rgb = rgb_cs * depth_cs
        rgb_spatial_ch_max = torch.max(depth_guide_rgb, dim=1, keepdim=True)[0]
        rgb_spatial_ch_avg = torch.mean(depth_guide_rgb, dim=1, keepdim=True)
        rgb_spatial_weight = torch.cat([rgb_spatial_ch_max, rgb_spatial_ch_avg], dim=1)
        rgb_out = self.fcca(self.rgb_ccs(rgb_spatial_weight) * rgb_cs)

        depth_gfe = self.depth_GFE(depth_cs)
        rgb_gfe = self.rgb_GFE(rgb_cs)
        depth_weight = torch.sigmoid(depth_gfe) * depth_gfe
        rgb_weight = torch.sigmoid(rgb_gfe) * rgb_gfe
        depth_out = self.ca(self.depth_conv(depth_weight + rgb_weight + depth))

        fused = self.fuse_conv(rgb_out + depth_out)
        return fused + rgb if self.use_residual else fused


if __name__ == "__main__":
    x_rgb = torch.randn(2, 128, 160, 160)
    x_depth = torch.randn(2, 128, 160, 160)
    taem = TAEM(128, 128, 128)
    y = taem(x_rgb, x_depth)
    print("TAEM out:", y.shape)
