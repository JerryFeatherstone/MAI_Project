"""Spatial blocks for the paired Dual C encoder comparison."""
import torch
from torch import nn

BACKBONES = ("Original", "ResNet3D", "MultiScale")


class Residual3D(nn.Module):
    """Two grouped spatial convolutions, with channel mixing before addition."""
    def __init__(self, channels, hidden, groups):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1, groups=groups, bias=False),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv3d(hidden, channels, 3, padding=1, groups=groups, bias=False),
            nn.Conv3d(channels, channels, 1, bias=False),
            nn.GroupNorm(4, channels))
        nn.init.constant_(self.body[-1].weight, 0.1)

    def forward(self, x):
        return x + self.body(x)


class MultiScale3D(nn.Module):
    """Parallel in-plane, contiguous 3D and dilated 3D filters at the same resolution."""
    def __init__(self):
        super().__init__()
        self.paths = nn.ModuleList([
            nn.Conv3d(12, 4, (1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.Conv3d(12, 4, 3, padding=1, bias=False),
            nn.Conv3d(12, 4, 3, padding=2, dilation=2, bias=False)])
        self.mix = nn.Sequential(nn.GroupNorm(3, 12), nn.SiLU(),
                                 nn.Conv3d(12, 12, 1, bias=False), nn.GroupNorm(4, 12))
        nn.init.constant_(self.mix[-1].weight, 0.1)

    def forward(self, x):
        return x + self.mix(torch.cat([path(x) for path in self.paths], dim=1))


def extend_spatial(encoder, backbone):
    """Keep original layer names/weights, both spatial strides and the ROI interface."""
    if backbone not in BACKBONES:
        raise ValueError(f"未知影像编码器 {backbone}")
    if backbone == "Original":
        return
    first = Residual3D(12, 12, 3) if backbone == "ResNet3D" else MultiScale3D()
    layers = nn.Sequential()
    for name, layer in encoder.spatial.named_children():
        layers.add_module(name, layer)
        if name == "2":
            layers.add_module("context", first)
    if backbone == "ResNet3D":
        layers.add_module("refine", Residual3D(16, 16, 2))
        layers.add_module("expand", Residual3D(16, 24, 4))
    encoder.spatial = layers
