"""Dual-scale 3D classifier with independent learned in-plane projections."""
import torch
from torch import nn

from .highres import FULL


def tile_views(images, patch=8):
    """Rearrange every CT and ROI pixel once, with no spatial reduction."""
    n, _, d, h, w = images.shape
    if patch not in (4, 8) or h % patch or w % patch:
        raise ValueError("分块尺寸必须是 4 或 8 且能整除输入平面")
    out = torch.empty((n, d, h//patch, w//patch, 2, patch, patch), dtype=torch.int8)
    for src, dst in zip(images.split(8), out.split(8)):
        tiles = src.view(-1, 2, d, h//patch, patch, w//patch, patch).permute(0, 2, 3, 5, 1, 4, 6)
        dst[..., 0, :, :] = (tiles[..., 0, :, :].to(torch.int16) - 70).to(torch.int8)
        dst[..., 1, :, :] = tiles[..., 1, :, :] * 70
    return out


class PairedViews:
    """Keep both scans indexed by exam. Materialize only the current batch."""
    def __init__(self, head, lesion, indices):
        if len(head) != len(lesion):
            raise ValueError("全局与局部样本数不一致")
        self.sources = (head, lesion)
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def batch(self, idx, flip=None):
        which = self.indices[idx]
        pair = []
        for source in self.sources:
            view = torch.index_select(source, 0, which)
            if flip is not None:
                view[flip] = view[flip].flip((2, 5))
            pair.append(view)
        return tuple(pair)

    def split(self, size):
        for idx in torch.arange(len(self.indices)).split(size):
            yield self.batch(idx)


class Encoder(nn.Module):
    def __init__(self, patch=8):
        super().__init__()
        # Learned filters cover every pixel, without mixing distant slices.
        self.area = patch ** 2
        self.project = nn.Linear(self.area * 2, 8, bias=False)
        self.stem = nn.Sequential(nn.BatchNorm3d(8), nn.SiLU())
        self.spatial = nn.Sequential(nn.Conv3d(8, 12, 3, 2, 1, bias=False),
                                     nn.BatchNorm3d(12), nn.SiLU(),
                                     nn.Conv3d(12, 16, 3, 2, 1, bias=False),
                                     nn.BatchNorm3d(16), nn.SiLU())
        self.res = nn.Sequential(nn.Conv3d(16, 16, 3, padding=1, groups=16, bias=False),
                                 nn.BatchNorm3d(16), nn.SiLU(), nn.Conv3d(16, 16, 1))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(16, 4, 1),
                                  nn.SiLU(), nn.Conv3d(4, 16, 1), nn.Sigmoid())

    def forward(self, image):
        # Equivalent to a 1xPxP convolution with stride 1xPxP. Keep the
        # pixel order inside each tile, translating to a matrix multiply.
        x = image.flatten(4).float()
        z = self.spatial(self.stem(self.project(x).movedim(-1, 1) / 70))
        z = z + self.res(z) * self.gate(z)
        mask = nn.functional.adaptive_avg_pool3d(x[..., self.area:].mean(-1).unsqueeze(1), z.shape[2:])
        dims = (2, 3, 4)
        focus = (z * mask).sum(dims) / mask.sum(dims).clamp_min(1e-8)
        return torch.cat((z.mean(dims), focus), 1)


class DualFusion(nn.Module):
    def __init__(self, features, global_patch=8, local_patch=8):
        super().__init__()
        self.head_view = Encoder(global_patch)
        self.lesion = Encoder(local_patch)
        self.tab = nn.Sequential(nn.Linear(features, 32), nn.SiLU())
        self.attention = nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 3),
                                       nn.Softmax(dim=1))
        self.classify = nn.Sequential(nn.Dropout(.35), nn.Linear(96, 1))

    def forward(self, images, features):
        head, local = images if isinstance(images, tuple) else (images[:, :FULL], images[:, FULL:])
        global_z = self.head_view(head)
        local_z = self.lesion(local)
        z = torch.stack([global_z, local_z, self.tab(features)], dim=1)
        w = self.attention(z.flatten(1))
        return self.classify((3 * w.unsqueeze(-1) * z).flatten(1)).squeeze(1)
