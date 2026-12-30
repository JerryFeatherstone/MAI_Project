"""Inner-validation epoch selection and fixed-length refits for the CNNs."""
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass
class EarlyStop:
    patience: int = 14
    min_delta: float = 0.001
    best: float = math.inf
    epoch: int = 0
    anchor: float = math.inf
    stale: int = 0

    def update(self, epoch, loss):
        if not math.isfinite(loss):
            raise ValueError("验证损失非有限值")
        if loss < self.best:
            self.best, self.epoch = loss, epoch
        if loss < self.anchor - self.min_delta:
            self.anchor, self.stale = loss, 0
        else:
            self.stale += 1
        return self.stale >= self.patience


def learning_rate(epoch, max_epochs):
    # Preserve the original 14-epoch baseline, then decay towards 1e-4.
    fraction = max(0, epoch - 14) / (max_epochs - 14)
    return .0001 + .0019 * (1 + math.cos(math.pi * fraction)) / 2


def train_run(factory, images, x, y, query_images, query_x, seed, max_epochs,
              validation_y=None, selected_epoch=None):
    """Choose epochs on an inner split OR predict at fixed epochs without labels."""
    selecting = validation_y is not None
    if selecting == (selected_epoch is not None) or max_epochs <= 14:
        raise ValueError("指定内层验证标签或预先选定的轮次，不能同时指定两者")
    if not selecting and not 1 <= selected_epoch <= max_epochs:
        raise ValueError("重训轮次越界")
    torch.manual_seed(seed)
    model = factory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    labels = torch.as_tensor(y, dtype=torch.float32)
    features = torch.as_tensor(x, dtype=torch.float32)
    query = torch.as_tensor(query_x, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1-labels).sum()/labels.sum())
    if selecting:
        target = torch.as_tensor(validation_y, dtype=torch.float32)
    stop = EarlyStop()
    history, scores = [], {}
    # Epoch 14 is recorded for a paired comparison, even if the optimum was earlier.
    limit = max_epochs if selecting else max(14, selected_epoch)
    for epoch in range(1, limit + 1):
        lr = learning_rate(epoch, max_epochs)
        optimizer.param_groups[0]["lr"] = lr
        model.train()
        total = 0.
        for idx in torch.randperm(len(y)).split(20):
            flip = torch.rand(len(idx)) < .5
            if hasattr(images, "batch"):
                batch = images.batch(idx, flip)
            else:
                batch = images[idx]
                axes = (2, 5) if batch.ndim == 7 else (-2,)
                batch[flip] = batch[flip].flip(axes)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch, features[idx]), labels[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        if not selecting and epoch not in (14, selected_epoch):
            continue
        model.eval()
        with torch.no_grad():
            size = 8 if hasattr(query_images, "batch") else 32
            logits = torch.cat([model(a, b) for a, b in
                                zip(query_images.split(size), query.split(size))])
        if selecting:
            val = loss_fn(logits, target).item()
            history.append((epoch, lr, total / len(y), val))
            if stop.update(epoch, val):
                break
        else:
            scores[epoch] = logits.sigmoid().numpy()
    return (stop.epoch, history) if selecting else (scores[selected_epoch], scores[14])
