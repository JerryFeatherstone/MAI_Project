import unittest

import torch

from src.dual import tile_views
from src.dual_c import make_model


class LayoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        raw = torch.randint(0, 141, (4, 2, 40, 32, 32), dtype=torch.uint8)
        raw[:, 1] = raw[:, 1] > 100
        self.tiles = tile_views(raw, 4)
        self.features = torch.randn(4, 22)

    def model(self, layout, **kwargs):
        torch.manual_seed(2026)
        return make_model("B Residual", 22, film=layout, **kwargs).eval()

    def test_legacy_and_invalid_layouts(self):
        torch.testing.assert_close(self.model(True).state_dict(),
                                   self.model("dual_early").state_dict())
        for layout in ("", "global", 1, None):
            with self.assertRaises(ValueError):
                self.model(layout)
        with self.assertRaises(ValueError):
            self.model("dual_late", sources="GL")

    def test_sites_gradients_and_bypass(self):
        base = self.model(False)
        rng = torch.get_rng_state()
        ref = base(self.tiles, self.features)
        for layout, sites, extra in [
            ("global_early", {"G1"}, 528),
            ("local_early", {"L1"}, 528),
            ("dual_early", {"G1", "L1"}, 1056),
            ("dual_late", {"G2", "L2"}, 1408),
            ("dual_both", {"G1", "L1", "G2", "L2"}, 2464),
        ]:
            with self.subTest(layout=layout):
                net = self.model(layout)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                modules = {view + depth: mod
                           for view, enc in zip("GL", (net.head_view, net.lesion))
                           for depth, mod in zip("12", (enc.film, enc.film_late))
                           if mod is not None}
                self.assertEqual(set(modules), sites)
                self.assertEqual(len(set(modules.values())), len(sites))
                self.assertEqual(sum(p.numel() for p in net.parameters()),
                                 sum(p.numel() for p in base.parameters()) + extra)
                out = net(self.tiles, self.features)
                self.assertTrue(torch.equal(out, ref))
                out.sum().backward()
                for site, mod in modules.items():
                    grad = mod.affine.weight.grad
                    self.assertEqual(grad.shape, (24 if site.endswith("1") else 32, 22))
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum(), 0)
                    with torch.no_grad():
                        mod.affine.weight.fill_(.1)
                self.assertFalse(torch.equal(net(self.tiles, self.features), ref))
                self.assertTrue(torch.equal(net(self.tiles, self.features, use_film=False), ref))

    def test_order_including_extended_encoder(self):
        for backbone in ("Original", "MultiScale", "ResNet3D"):
            enc = self.model("dual_both", backbone=backbone).head_view
            events = []
            for name, layer in (("norm1", enc.spatial.get_submodule("1")),
                                ("film1", enc.film), ("act1", enc.spatial.get_submodule("2")),
                                ("norm2", enc.spatial.get_submodule("4")),
                                ("film2", enc.film_late), ("act2", enc.spatial.get_submodule("5"))):
                layer.register_forward_hook(lambda m, x, y, tag=name: events.append(tag))
            enc(self.tiles[:, :24], self.features)
            self.assertEqual(events, ["norm1", "film1", "act1", "norm2", "film2", "act2"])
