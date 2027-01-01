"""Check the standalone notebook against the original experiments on synthetic inputs."""
import ast
import json
from pathlib import Path
import types
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from src import imaging, highres
from src.dual_c import train_stage, predict


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        book = json.loads((Path(__file__).parents[1] / "Final_Project.ipynb").read_text(encoding="utf8"))
        cls.nb = types.ModuleType("report")
        names = {"setup", "volumes", "features", "protocol", "traditional", "encoder",
                 "network", "augmentation", "fit", "intervals"}
        stop = {"setup": 'print("Python"', "protocol": "splits = fixed_folds",
                "network": "params = pd.DataFrame", "intervals": "weights=resample_counts"}
        for c in book["cells"]:
            if c["cell_type"] != "code":
                continue
            source = "".join(c["source"])
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith("src")
            tag = c["metadata"]["tags"][0]
            if tag in names:
                code = source.split(stop.get(tag, "# END OF CELL"))[0]
                exec(code, cls.nb.__dict__)
                names.remove(tag)
        assert not names
        torch.set_num_threads(2)

    def test_original_feature_and_voxel_semantics(self):
        rng = np.random.default_rng(1)
        ct = rng.integers(0, 90, (42, 41, 6), dtype=np.int16)
        roi = np.zeros_like(ct, dtype=bool)
        roi[13:25, 14:22, 1:4] = True
        roi[37, 38, 5] = True
        step = np.array([.7, .8, 4.])
        x, _ = imaging.describe(ct, roi, step)
        self.assertEqual(self.nb.describe(ct, roi, step), x)
        np.testing.assert_array_equal(self.nb.encode(ct, roi, step), highres.encode(ct, roi, step))

    def test_matched_training(self):
        r = self.nb
        rng = np.random.default_rng(8)
        x = rng.normal(size=(24, 22))
        y = (np.arange(24) % 4 == 0).astype(int)
        raw = torch.from_numpy(rng.integers(0, 141, (24, 2, 40, 16, 16), dtype=np.uint8))
        raw[:, 1] = raw[:, 1] > 100
        tiles = r.tile_views(raw, 4)
        bank = torch.stack([tiles, tiles.flip(2)], 1)
        fit = np.arange(20)
        ids = np.arange(20, 24)
        for name, sources in [("GL", "GL"), ("B", "GLT"), ("T only", "T"), (r.MAIN, "GLT")]:
            with self.subTest(model=name):
                net, std, _, _ = r.fit_net(name, tiles, bank, x, y, fit, 3407, epochs=2)
                old, scaler, _, _ = train_stage("B Residual", tiles, bank, x, y, fit, 3407,
                                                epochs=2, sources=sources,
                                                film="global_early" if name == r.MAIN else False)
                np.testing.assert_allclose(r.probability(net, std, tiles, x, ids),
                                           predict(old, scaler, tiles, ids, x), atol=1e-7)

    def test_film_only_routes_and_gradient(self):
        r = self.nb
        torch.manual_seed(2026)
        net = r.DualC(22, **r.ARMS["FiLM only"]).eval()
        self.assertIsNone(net.tab)
        self.assertIsNone(net.local_view.film)
        z = torch.randn(4, 40, 4, 4, 2, 4, 4)
        x = torch.randn(4, 22, requires_grad=True)
        out = net(z, x)
        self.assertTrue(torch.equal(out, net(z, x, use_film=False)))
        out.sum().backward()
        w = net.global_view.film.affine.weight
        self.assertGreater(w.grad.abs().sum().item(), 0)
        with torch.no_grad():
            w.fill_(.1)
        self.assertFalse(torch.equal(net(z, x), net(z, -x)))
        self.assertTrue(torch.equal(net(z, x, use_film=False), net(z, -x, use_film=False)))

    def test_paired_bootstrap_ties(self):
        y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
        p = np.array([.4, .7, .7, .1, .6, .1, .2, .8])
        w = self.nb.resample_counts(y, draws=32)
        self.assertTrue((w[:, y == 1].sum(1) == 4).all())
        self.assertTrue((w[:, y == 0].sum(1) == 4).all())
        for row, scores in zip(w, self.nb.weighted_ranking(y, p, w)):
            a, b = np.repeat(y, row), np.repeat(p, row)
            np.testing.assert_allclose(scores, [roc_auc_score(a, b), average_precision_score(a, b)])
