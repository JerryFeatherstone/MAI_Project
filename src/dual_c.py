"""Controlled Dual C experiments and residual-fusion source ablations."""
from copy import deepcopy
import math

import nibabel as nib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler

from .dual import DualFusion, FiLM, FusionGain, tile_views
from .encoders import extend_spatial
from .guidance import configure_guidance, supervised_loss
from .highres import FULL, SIDE
from .imaging import discover
from .training import EarlyStop, learning_rate

STAGES = ("C", "+Train", "+Aug", "+Conv", "+Balance")
NO_CONV = "Balance - Conv"
FUSION_MODES = {"A Channel": "channel", "B Residual": "residual"}
# Views modulated immediately after the first and second spatial norms.
FILM_LAYOUTS = {
    "dual_early": ("GL", ""),
    "global_early": ("G", ""),
    "local_early": ("L", ""),
    "dual_late": ("", "GL"),
    "dual_both": ("GL", "GL"),
}


def training_level(stage):
    """Keep each independent comparison on its original training recipe."""
    if stage in FUSION_MODES:
        return STAGES.index("+Aug")
    return STAGES.index("+Balance" if stage == NO_CONV else stage)


def make_model(stage, n_features, *, sources="GLT", backbone="Original", guidance="Original",
               film=False):
    """G = global, L = lesion, T = numeric features. Default keeps all three."""
    if sources not in ("G", "L", "T", "GL", "GT", "LT", "GLT"):
        raise ValueError("特征来源须为 G、L、T 按此顺序组成的非空子集")
    if sources != "GLT" and stage != "B Residual":
        raise ValueError("特征来源消融仅用于 B Residual")
    if film is True:  # Preserve the original FiLM experiment.
        film = "dual_early"
    if film is not False and (not isinstance(film, str) or film not in FILM_LAYOUTS):
        raise ValueError(f"未知 FiLM 位置 {film}")
    if film and (sources != "GLT" or stage != "B Residual"):
        raise ValueError("FiLM 需要 B Residual 的完整 GLT 输入")
    if backbone != "Original" and (stage != "B Residual" or sources == "T"):
        raise ValueError("新编码器仅用于含影像的 B Residual 组")
    if guidance != "Original" and (stage != "B Residual" or sources not in ("GL", "GLT")):
        raise ValueError("引导实验需要 B Residual 的全局和局部影像分支")
    level = training_level(stage)
    net = DualFusion(n_features, 4, 4)
    if stage in FUSION_MODES:
        # Keep common weights and the subsequent CPU dropout sequence paired.
        with torch.random.fork_rng(devices=[]):
            net.attention[2] = nn.Linear(16, 96)
            net.attention[3] = FusionGain(FUSION_MODES[stage])
    for encoder in (net.head_view, net.lesion):
        if level >= 1:
            # Eliminate the running-statistic dependence of validation predictions.
            encoder.stem[0] = nn.GroupNorm(4, 8)
            encoder.spatial[1] = nn.GroupNorm(4, 12)
            encoder.spatial[4] = nn.GroupNorm(4, 16)
            encoder.res[1] = nn.GroupNorm(4, 16)
        if level >= 3:
            # Draw the same parameters in both arms so subsequent dropout uses
            # the same RNG sequence. The ablation keeps the original 3D layer.
            planar = nn.Conv3d(8, 12, (1, 3, 3), stride=(1, 2, 2),
                               padding=(0, 1, 1), bias=False)
            if stage != NO_CONV:
                encoder.spatial[0] = planar
    # Pair original weights and dropout across encoders, without sharing the two views.
    if backbone != "Original":
        with torch.random.fork_rng(devices=[]):
            extend_spatial(net.head_view, backbone)
            extend_spatial(net.lesion, backbone)
    if guidance != "Original":
        configure_guidance(net, guidance)
    if film:
        early, late = FILM_LAYOUTS[film]
        with torch.random.fork_rng(devices=[]):
            for view, encoder in zip("GL", (net.head_view, net.lesion)):
                if view in early:
                    encoder.film = FiLM(n_features, encoder.spatial.get_submodule("1").num_channels)
                if view in late:
                    encoder.film_late = FiLM(n_features, encoder.spatial.get_submodule("4").num_channels)
    # Drop encoders only after initialization to pair common weights and RNG.
    for code, name in zip("GLT", ("head_view", "lesion", "tab")):
        if code not in sources:
            setattr(net, name, None)
    return net


def warm_cosine(epoch):
    """Four warmup epochs then cosine to the floor at epoch 32."""
    if epoch <= 4:
        return .0001 + .0009 * (epoch - 1) / 3
    t = min(1., (epoch - 4) / 28)
    return .00005 + .00095 * (1 + math.cos(math.pi * t)) / 2


def translated(pair, offsets):
    """In-plane translation without interpolation or wraparound, per 3D view."""
    out = np.zeros_like(pair)  # packed CT zero represents -20 HU, mask zero = background
    for part, (dx, dy) in zip((slice(0, FULL), slice(FULL, None)), offsets):
        view = pair[:, part]
        h, w = view.shape[-2:]
        if abs(dx) >= h or abs(dy) >= w:
            return pair
        src_x, dst_x = slice(max(-dx, 0), min(h, h-dx)), slice(max(dx, 0), min(h, h+dx))
        src_y, dst_y = slice(max(-dy, 0), min(w, w-dy)), slice(max(dy, 0), min(w, w+dy))
        target = out[:, part]
        target[:, :, dst_x, dst_y] = view[:, :, src_x, src_y]
        if target[1].sum() != view[1].sum():
            return pair  # reject the entire transform if either view loses ROI
    return out


def augmentation_bank(high, data, train_idx, seed, root="data"):
    """Build two in-memory translations per Train exam, using no fitted statistics."""
    pairs = discover(root)
    if np.any(data["split"][train_idx] != "Train") or len(high) != len(pairs):
        raise ValueError("平移增强仅限 Train 样本，且索引必须与原片一致")
    rng = np.random.default_rng(seed)
    width = list(data["names"]).index("width_mm")
    bank = torch.empty((len(train_idx), 2, high.shape[2], SIDE//4, SIDE//4, 2, 4, 4),
                       dtype=torch.int8)
    for i, j in enumerate(train_idx):
        shape = np.array(nib.load(pairs[j][2]).shape[:2])
        g = shape * data["spacing"][j, :2] / SIDE
        l = max(128., data["X"][j, width]+8.) / SIDE
        offsets = rng.integers(-3, 4, size=(2, 2))
        for k, mm in enumerate(offsets):
            if not mm.any():
                mm[0] = 2
            shifts = np.rint([mm/g, mm/l]).astype(int)
            new = translated(high[j], shifts)
            bank[i, k] = tile_views(torch.from_numpy(new[None]), 4)[0]
    return bank


def train_batches(labels, balanced, generator):
    """Stratification without replacement, one visit per exam per epoch."""
    n = len(labels)
    if not balanced:
        yield from torch.randperm(n, generator=generator).split(20)
        return
    counts = torch.bincount(labels.long(), minlength=2)
    if min(counts) < math.ceil(n / 20):
        raise ValueError("无法在每批中同时覆盖两类样本")
    # The coursework splits have exactly 1:3 CVST:PICH (including the last batch).
    if counts[0] != 3 * counts[1]:
        raise ValueError("当前分层批次按本课程 Train 的 1:3 类别比例设计")
    pools = []
    for c in (0, 1):
        idx = torch.where(labels == c)[0]
        pools.append(idx[torch.randperm(len(idx), generator=generator)])
    for neg, pos in zip(pools[0].split(15), pools[1].split(5)):
        batch = torch.cat([neg, pos])
        yield batch[torch.randperm(len(batch), generator=generator)]


def balanced_focal(logits, y, pos_weight):
    """Binary focal loss, gamma=1, weighted once for the training class ratio."""
    signed = logits * (2*y - 1)
    weight = 1 + y * (pos_weight - 1)
    return (weight * torch.sigmoid(-signed) * F.softplus(-signed)).mean()


@torch.no_grad()
def infer(model, tiles, indices, x, *, use_film=True):
    model.eval()
    if model.head_view is None and model.lesion is None:
        return torch.cat([model(None, part) for part in x.split(8)])
    return torch.cat([model(tiles[i], part, use_film=use_film) for i, part in
                      zip(indices.split(8), x.split(8))])


def train_stage(stage, tiles, bank, X, y, fit, seed, *, monitor=None, epochs=None,
                sources="GLT", backbone="Original", guidance="Original", film=False):
    """An inner run restores its minimum validation loss. A full refit uses no labels outside fit."""
    if (monitor is None) == (epochs is None):
        raise ValueError("指定监测子集或固定轮次，两者只能选一项")
    if monitor is not None and np.intersect1d(fit, monitor).size:
        raise ValueError("拟合和监测样本重叠")
    level = training_level(stage)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed + 1000)
    aug = torch.Generator().manual_seed(seed + 2000)
    shifts = torch.Generator().manual_seed(seed + 3000)
    model = make_model(stage, X.shape[1], sources=sources, backbone=backbone, guidance=guidance,
                       film=film)
    scal = StandardScaler().fit(X[fit]) if model.tab is not None else None
    def T(v):
        return torch.as_tensor(v, dtype=torch.float32)
    def numeric(indices):
        return T(scal.transform(X[indices])) if scal is not None else torch.empty(len(indices), 0)
    x, labels = numeric(fit), T(y[fit])
    ids = torch.as_tensor(fit, dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    ratio = (1-labels).sum()/labels.sum()
    bce = nn.BCEWithLogitsLoss(pos_weight=ratio)
    stop = EarlyStop(patience=14, min_delta=.001)
    if monitor is not None:
        valid_ids = torch.as_tensor(monitor, dtype=torch.long)
        valid_x, valid_y = numeric(monitor), T(y[monitor])
    history = []
    best_state = None
    for epoch in range(1, (epochs or 80)+1):
        model.train()
        lr = warm_cosine(epoch) if level else learning_rate(epoch, 80)
        optimizer.param_groups[0]["lr"] = lr
        train_sum = 0.
        for idx in train_batches(labels, level == 4, order):
            batch = None
            if sources != "T":
                batch_ids = ids[idx]
                batch = tiles[batch_ids]
                flip = torch.rand(len(idx), generator=aug) < .5
                if level >= 2:
                    # 50% unshifted, 25% each of two fixed shifts; same mask/CT transform.
                    pick = torch.randint(4, (len(idx),), generator=shifts)
                    use = pick < 2
                    batch[use] = bank[batch_ids[use], pick[use]]
                batch[flip] = batch[flip].flip((2, 5))
            optimizer.zero_grad(set_to_none=True)
            if model.aux_heads is not None:
                outputs = model(batch, x[idx], return_aux=True)
                logits = outputs[0]  # report the same main BCE in every arm
                loss = supervised_loss(outputs, labels[idx], bce)
            else:
                logits = model(batch, x[idx])
                loss = balanced_focal(logits, labels[idx], ratio) if level == 4 else bce(logits, labels[idx])
            loss.backward()
            if level:
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            train_sum += bce(logits.detach(), labels[idx]).item() * len(idx)
        if monitor is not None:
            val = bce(infer(model, tiles, valid_ids, valid_x), valid_y).item()
            history.append((epoch, lr, train_sum/len(fit), val))
            finished = stop.update(epoch, val)
            if stop.epoch == epoch:
                best_state = deepcopy(model.state_dict())
            if finished:
                break
    if monitor is not None:
        model.load_state_dict(best_state)
    return model, scal, (stop.epoch if monitor is not None else epochs), history


def predict(model, scaler, tiles, indices, X, *, use_film=True):
    x = (torch.as_tensor(scaler.transform(X[indices]), dtype=torch.float32)
         if model.tab is not None else torch.empty(len(indices), 0))
    return infer(model, tiles, torch.as_tensor(indices, dtype=torch.long), x,
                 use_film=use_film).sigmoid().numpy()
