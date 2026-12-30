import unittest

import torch
from src.dual import FusionGain, tile_views
from src.dual_c import FUSION_MODES, make_model, training_level


class FusionTests(unittest.TestCase):
    def test_branch_compatibility(self):
        z = torch.randn(4, 3, 32)
        logits = torch.randn(4, 3)
        expected = 3 * logits.softmax(dim=1).unsqueeze(-1) * z
        torch.testing.assert_close(FusionGain("branch")(logits) * z, expected)

    def test_channel_competition_and_independent_residual(self):
        x = torch.zeros(2, 96)
        x[0, 4] = 2.
        a, b = (FusionGain(mode)(x) for mode in ("channel", "residual"))
        torch.testing.assert_close(a.sum(1), torch.full((2, 32), 3.))
        self.assertGreater(a[0, 0, 4], 1)
        self.assertLess(a[0, 1, 4], 1)
        self.assertTrue((a[:, :, 5:] == 1).all())
        self.assertEqual(int((b != 1).sum()), 1)
        self.assertTrue(((b >= .5) & (b <= 1.5)).all())
        self.assertGreater(b[0, 0, 4], 1)
        for gain in (a, b):
            torch.testing.assert_close(gain[1], torch.ones(3, 32))
        with self.assertRaises(ValueError):
            FusionGain("unknown")

    def test_pairing_and_training_recipe(self):
        torch.manual_seed(42)
        ref = make_model("+Aug", 22)
        rng = torch.get_rng_state()
        states = []
        for stage, mode in FUSION_MODES.items():
            torch.manual_seed(42)
            net = make_model(stage, 22)
            self.assertEqual(net.attention[-1].mode, mode)
            self.assertEqual(training_level(stage), training_level("+Aug"))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            states.append(net.state_dict())
            for k, v in ref.state_dict().items():
                if not k.startswith("attention.2."):
                    self.assertTrue(torch.equal(v, states[-1][k]), k)
        torch.testing.assert_close(*states)

    def test_all_branches_receive_gradients(self):
        torch.set_num_threads(2)
        tiles = tile_views(torch.randint(0, 2, (3, 2, 40, 16, 16), dtype=torch.uint8), 4)
        for stage in FUSION_MODES:
            net = make_model(stage, 22)
            scores = net(tiles, torch.randn(3, 22))
            self.assertEqual(scores.shape, (3,))
            scores.sum().backward()
            for part in (net.head_view, net.lesion, net.tab, net.attention, net.classify):
                grads = torch.cat([p.grad.flatten() for p in part.parameters()])
                self.assertTrue(torch.isfinite(grads).all())
                self.assertGreater(grads.abs().sum(), 0)
