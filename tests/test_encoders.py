import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.dual import tile_views
from src.dual_c import make_model, train_stage, predict
from src.encoders import BACKBONES, MultiScale3D, Residual3D
from src.stability import CONFIGS, fixed_folds, validate_seed, refit_all


class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026)

    def model(self, kind, sources="GLT"):
        torch.manual_seed(2026)
        return make_model("B Residual", 22, sources=sources, backbone=kind)

    def test_paired_initialization(self):
        base = self.model("Original")
        state = torch.get_rng_state()
        for kind in BACKBONES[1:]:
            net = self.model(kind)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            weights = net.state_dict()
            for k, v in base.state_dict().items():
                self.assertTrue(torch.equal(v, weights[k]), k)
            extra = [k for k in weights if k not in base.state_dict()]
            self.assertTrue(extra)
            self.assertTrue(all(k.startswith(("head_view.spatial.", "lesion.spatial.")) for k in extra))
            self.assertFalse(torch.equal(next(net.head_view.spatial.context.parameters()),
                                         next(net.lesion.spatial.context.parameters())))
            gl = self.model(kind, "GL")
            self.assertIsNone(gl.tab)
            for k, v in gl.state_dict().items():
                self.assertTrue(torch.equal(weights[k], v), k)

    def test_parallel_filters_and_residual_stages(self):
        ms = self.model("MultiScale").head_view.spatial
        self.assertIsInstance(ms.context, MultiScale3D)
        paths = ms.context.paths
        self.assertEqual([m.kernel_size for m in paths], [(1,3,3),(3,3,3),(3,3,3)])
        self.assertEqual(paths[2].dilation, (2,2,2))
        blocks = [m for m in self.model("ResNet3D").head_view.spatial if isinstance(m, Residual3D)]
        self.assertEqual([m.body[0].out_channels for m in blocks], [12,16,24])
        for kind in BACKBONES:
            net = self.model(kind)
            for depth, branch in [(24,net.head_view), (16,net.lesion)]:
                z = branch.spatial(torch.randn(1,8,depth,64,64))
                self.assertEqual(z.shape, (1,16,depth//4,16,16))

    def test_gradients_and_gl_isolation(self):
        tiles = tile_views(torch.randint(0,2,(3,2,40,32,32),dtype=torch.uint8),4)
        for kind in BACKBONES[1:]:
            gl = self.model(kind, "GL").eval()
            scores = gl(tiles, torch.empty(3,0))
            torch.testing.assert_close(scores, gl(tiles, torch.full((3,22), float("nan"))))
            scores.sum().backward()
            for name, p in gl.named_parameters():
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                if any(k in name for k in (".context.",".refine.",".expand.")):
                    self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_train_and_refit_routes(self):
        tiles = tile_views(torch.randint(0,2,(20,2,40,16,16),dtype=torch.uint8),4)
        bank = torch.stack([tiles,tiles],1)
        x = np.random.default_rng(7).normal(size=(20,22))
        y = (np.arange(20)%4==0).astype(int)
        for kind in BACKBONES[1:]:
            for source in ("GL","GLT"):
                net, scaler, n, _ = train_stage("B Residual", tiles, bank, x, y, np.arange(16),
                                                 42, epochs=1, sources=source, backbone=kind)
                pred = predict(net, scaler, tiles, np.arange(16,20), x)
                self.assertTrue(np.isfinite(pred).all())
                self.assertEqual(n, 1)
                self.assertEqual(scaler is None, source == "GL")
        cfg = {k:CONFIGS[k] for k in ("GL","GLT")}
        with patch("src.stability.train_stage", return_value=(None,None,1,[(1,.001,.5,.6)])) as fit, \
                patch("src.stability.predict", side_effect=lambda m,s,t,i,x: np.full(len(i), .5)):
            _, _, cv = validate_seed(2026,fixed_folds(y),tiles,bank,x,y,configs=cfg,backbone="MultiScale")
            result = refit_all(cv,tiles,bank,x,y,tiles,x,y,configs=cfg,backbone="MultiScale")
            self.assertEqual(result.Model.tolist(), list(cfg))
            self.assertEqual(fit.call_count, 12)
            self.assertTrue(all(c.kwargs["backbone"]=="MultiScale" for c in fit.call_args_list))

    def test_invalid_backbones(self):
        with self.assertRaises(ValueError):
            self.model("unknown")
        with self.assertRaises(ValueError):
            self.model("ResNet3D", "T")
        with self.assertRaises(ValueError):
            make_model("+Aug",22,backbone="MultiScale")
