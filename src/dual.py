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


class FiLM(nn.Module):
    """Bounded feature-wise modulation using fit-standardized numeric features."""
    def __init__(self, features, channels):
        super().__init__()
        self.affine = nn.Linear(features, 2 * channels, bias=False)
        nn.init.zeros_(self.affine.weight)

    def forward(self, x, condition):
        delta, shift = (0.5 * self.affine(condition).tanh()).chunk(2, dim=1)
        return x * (1 + delta[:, :, None, None, None]) + shift[:, :, None, None, None]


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
        self.roi_gain = None
        self.film = None
        self.film_late = None

    def forward(self, image, condition=None):
        # Equivalent to a 1xPxP convolution with stride 1xPxP. Keep the
        # pixel order inside each tile, translating to a matrix multiply.
        x = image.flatten(4).float()
        z = self.stem(self.project(x).movedim(-1, 1) / 70)
        if condition is None or (self.film is None and self.film_late is None):
            z = self.spatial(z)
        else:
            # Original GroupNorm names persist even if a context block is inserted.
            for name, layer in self.spatial.named_children():
                z = layer(z)
                if name == "1" and self.film is not None:
                    z = self.film(z, condition)
                elif name == "4" and self.film_late is not None:
                    z = self.film_late(z, condition)
        z = z + self.res(z) * self.gate(z)
        mask = nn.functional.adaptive_avg_pool3d(x[..., self.area:].mean(-1).unsqueeze(1), z.shape[2:])
        if self.roi_gain is not None:
            # tile_views packs mask values as 0 and 70. Use fractional
            # coverage for attention while keeping the original pooling.
            z = z * self.roi_gain(z, mask / 70)
        dims = (2, 3, 4)
        focus = (z * mask).sum(dims) / mask.sum(dims).clamp_min(1e-8)
        return torch.cat((z.mean(dims), focus), 1)


class FusionGain(nn.Module):
    """Convert joint logits to multipliers broadcastable to [batch, 3, 32]."""
    def __init__(self, mode):
        super().__init__()
        if mode not in ("branch", "channel", "residual"):
            raise ValueError(f"未知融合方式 {mode}")
        self.mode = mode

    def forward(self, logits):
        if self.mode == "branch":
            return 3 * logits.softmax(dim=1).unsqueeze(-1)
        scores = logits.unflatten(1, (3, 32))
        if self.mode == "channel":
            return 3 * scores.softmax(dim=1)
        # z + z * (sigmoid(scores) - 0.5), with unit gain at zero.
        return 0.5 + scores.sigmoid()


class DualFusion(nn.Module):
    def __init__(self, features, global_patch=8, local_patch=8):
        super().__init__()
        self.head_view = Encoder(global_patch)
        self.lesion = Encoder(local_patch)
        self.tab = nn.Sequential(nn.Linear(features, 32), nn.SiLU())
        self.attention = nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 3),
                                       FusionGain("branch"))
        self.classify = nn.Sequential(nn.Dropout(.35), nn.Linear(96, 1))
        self.aux_heads = None

    def forward(self, images, features, *, return_aux=False, use_film=True):
        # A missing branch has no parameters and is absent from both the
        # gate input and the classifier. Keep the other coordinates fixed.
        if images is None:
            head, local = None, None
        else:
            head, local = images if isinstance(images, tuple) else (images[:, :FULL], images[:, FULL:])
        condition = features if use_film else None
        parts = [module(value, condition) if module is not None else features.new_zeros(len(features), 32)
                 for module, value in ((self.head_view, head), (self.lesion, local))]
        parts.append(self.tab(features) if self.tab is not None else features.new_zeros(len(features), 32))
        z = torch.stack(parts, dim=1)
        gain = self.attention(z.flatten(1))
        main = self.classify((gain * z).flatten(1)).squeeze(1)
        if return_aux:
            if self.aux_heads is None:
                raise ValueError("此模型未配置辅助分类头")
            return main, self.aux_heads[0](parts[0]).squeeze(1), self.aux_heads[1](parts[1]).squeeze(1)
        return main
