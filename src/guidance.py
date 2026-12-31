"""ROI-conditioned spatial gates and training-only branch supervision."""
import torch
from torch import nn

GUIDANCE = ("Original", "ROI", "Aux", "Both")
AUX_WEIGHT = 0.2


class ROISpatialGain(nn.Module):
    """One spatial gain shared by all channels, initialized to identity."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(3, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, features, coverage):
        summary = torch.cat((features.mean(1, keepdim=True),
                             features.amax(1, keepdim=True), coverage), dim=1)
        return 0.5 + self.conv(summary).sigmoid()


def configure_guidance(net, variant):
    if variant not in GUIDANCE:
        raise ValueError(f"未知引导方案 {variant}")
    # Install the two heads first so they have the same initial weights
    # in Aux and Both. The main dropout stream is unchanged in all arms.
    with torch.random.fork_rng(devices=[]):
        if variant in ("Aux", "Both"):
            net.aux_heads = nn.ModuleList([nn.Linear(32, 1), nn.Linear(32, 1)])
        if variant in ("ROI", "Both"):
            net.head_view.roi_gain = ROISpatialGain()
            net.lesion.roi_gain = ROISpatialGain()


def supervised_loss(outputs, target, criterion):
    main, global_logit, local_logit = outputs
    return criterion(main, target) + AUX_WEIGHT * (
        criterion(global_logit, target) + criterion(local_logit, target))
