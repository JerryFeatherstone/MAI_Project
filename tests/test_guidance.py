import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.dual import tile_views
from src.dual_c import make_model, train_stage, predict
from src.guidance import GUIDANCE, ROISpatialGain, supervised_loss


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        raw = torch.randint(0, 141, (12, 2, 40, 32, 32), dtype=torch.uint8)
        raw[:, 1] = 0
        raw[:, 1, :, :8, :8] = 1
        self.tiles = tile_views(raw, 4)
        self.x = torch.randn(12, 22)
        self.y = (np.arange(12) % 4 == 0).astype(int)

    @staticmethod
    def net(variant):
        torch.manual_seed(42)
        return make_model("B Residual", 22, guidance=variant)

    def test_identity_and_paired_rng(self):
        base = self.net("Original").eval()
        rng = torch.get_rng_state()
        expected = base(self.tiles, self.x)
        for variant in GUIDANCE[1:]:
            model = self.net(variant).eval()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for key, value in base.state_dict().items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
            self.assertTrue(torch.equal(model(self.tiles, self.x), expected))
            self.assertEqual(model.aux_heads is not None, variant in ("Aux", "Both"))
            self.assertEqual(model.head_view.roi_gain is not None, variant in ("ROI", "Both"))
        torch.testing.assert_close(self.net("Aux").aux_heads.state_dict(),
                                   self.net("Both").aux_heads.state_dict())

    def test_spatial_gain_uses_aligned_coverage(self):
        model = self.net("ROI")
        self.assertIsNot(model.head_view.roi_gain, model.lesion.roi_gain)
        masks = []
        def capture(module, inputs, output):
            masks.append(inputs[1])
        for branch in (model.head_view, model.lesion):
            branch.roi_gain.register_forward_hook(capture)
        model(self.tiles, self.x)
        for depth, mask in zip((6,4), masks, strict=True):
            self.assertEqual(mask.shape, (12, 1, depth, 2, 2))
            self.assertTrue((mask[..., 0, 0] == .25).all())
            self.assertTrue((mask[..., 1, :] == 0).all())
        layer = ROISpatialGain()
        with torch.no_grad():
            layer.conv.weight[0, 2, 1, 1, 1] = 2.
        gain = layer(torch.ones(12,16,6,2,2), masks[0])
        torch.testing.assert_close(gain, .5 + (2*masks[0]).sigmoid())
        self.assertTrue(((gain >= 1) & (gain < 1.5)).all())

    def test_auxiliary_loss_gradient_and_isolation(self):
        model = self.net("Both")
        scores = model(self.tiles, self.x, return_aux=True)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.))
        target = torch.tensor(self.y, dtype=torch.float32)
        expected = sum(w * criterion(s, target) for s, w in zip(scores,(1.,.2,.2)))
        torch.testing.assert_close(supervised_loss(scores,target,criterion), expected)
        for i, branch in enumerate((model.head_view, model.lesion)):
            model.zero_grad(set_to_none=True)
            scores[i+1].sum().backward(retain_graph=True)
            self.assertGreater(branch.project.weight.grad.abs().sum(), 0)
            self.assertIsNone((model.lesion, model.head_view)[i].project.weight.grad)
            self.assertIsNone(model.tab[0].weight.grad)
            self.assertIsNone(model.attention[0].weight.grad)
        model.zero_grad(set_to_none=True)
        supervised_loss(scores,target,criterion).backward()
        for branch in (model.head_view, model.lesion):
            self.assertGreater(branch.roi_gain.conv.weight.grad.abs().sum(), 0)
        model.eval()
        with patch.object(model.aux_heads[0],"forward",side_effect=AssertionError):
            self.assertEqual(model(self.tiles,self.x).shape, (12,))

    def test_refit_uses_auxiliary_loss_only_for_training(self):
        bank = torch.stack([self.tiles]*2, 1)
        for variant in GUIDANCE:
            with patch("src.dual_c.supervised_loss", wraps=supervised_loss) as loss:
                net, scal, _, _ = train_stage("B Residual", self.tiles, bank, self.x.numpy(),
                                              self.y, np.arange(8), 42, sources="GL",
                                              epochs=1, guidance=variant)
                self.assertEqual(loss.call_count, int(variant in ("Aux","Both")))
                p = predict(net, scal, self.tiles, np.arange(8,12), self.x.numpy())
                self.assertTrue(np.isfinite(p).all())
                if variant in ("ROI","Both"):
                    self.assertGreater(net.lesion.roi_gain.conv.weight.abs().sum(), 0)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            self.net("typo")
        with self.assertRaises(ValueError):
            make_model("B Residual", 22, sources="LT", guidance="Aux")
        with self.assertRaises(ValueError):
            make_model("+Aug", 22, guidance="ROI")
