import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.dual import tile_views
from src.dual_c import make_model, train_stage, predict
from src.stability import CONFIGS, SEEDS, fixed_folds, paired_deltas


class StabilityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(34)
        self.tiles = tile_views(torch.randint(0, 2, (12, 2, 40, 16, 16), dtype=torch.uint8), 4)
        self.x = torch.randn(12, 22)

    def test_fixed_partitions(self):
        y = np.arange(200) % 4 == 0
        folds = fixed_folds(y)
        for i, (pool, outer) in enumerate(StratifiedKFold(
                5, shuffle=True, random_state=2026).split(self.x.new_zeros(200), y)):
            fit, monitor = train_test_split(pool, test_size=.2, stratify=y[pool], random_state=2027+i)
            for got, expected in zip(folds[i], (fit, monitor, outer)):
                np.testing.assert_array_equal(got, expected)
        self.assertEqual(len({s+i for s in SEEDS for i in range(6)}), len(SEEDS)*6)

    def test_kept_weights_and_excluded_inputs(self):
        torch.manual_seed(31)
        ref = make_model("B Residual", 22).state_dict()
        state = torch.get_rng_state()
        for sources in ("G", "L", "T", "GL", "GT", "LT", "GLT"):
            torch.manual_seed(31)
            net = make_model("B Residual", 22, sources=sources).eval()
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            for k, v in net.state_dict().items():
                self.assertTrue(torch.equal(v, ref[k]))
            for c, module in zip("GLT", (net.head_view, net.lesion, net.tab)):
                self.assertEqual(c in sources, module is not None)
            altered, x = self.tiles.clone(), self.x.clone()
            if "G" not in sources:
                altered[:, :24] = 0
            if "L" not in sources:
                altered[:, 24:] = 0
            if "T" not in sources:
                x.fill_(float("nan"))
            with torch.no_grad():
                torch.testing.assert_close(net(altered, x), net(self.tiles, self.x), rtol=0, atol=0)
        for invalid in ("", "GG", "H", "TG"):
            with self.assertRaises(ValueError):
                make_model("B Residual", 22, sources=invalid)
        with self.assertRaises(ValueError):
            make_model("+Aug", 22, sources="GT")

    def test_training_and_prediction_with_missing_data(self):
        y = (np.arange(12) % 4 == 0).astype(int)
        for s in ("G", "L", "T", "GL", "GT", "LT"):
            images = self.tiles if s != "T" else None
            bank = torch.stack([images]*2, 1) if images is not None else None
            x = self.x.numpy() if "T" in s else np.full((12, 22), np.nan)
            net, scaler, _, _ = train_stage("B Residual", images, bank, x, y, np.arange(8),
                                            99, epochs=1, sources=s)
            self.assertEqual(scaler is None, "T" not in s)
            p = predict(net, scaler, images, np.arange(8, 12), x)
            self.assertTrue(np.isfinite(p).all())

    def test_paired_differences_match_by_key(self):
        frame = pd.DataFrame([(s, f, name, i+s+f, -i) for s in SEEDS for f in range(1, 6)
                              for i, name in enumerate(CONFIGS)],
                             columns=["Seed","Fold","Model","AUC","AP"])
        d = paired_deltas(frame.sample(frac=1, random_state=12))
        for label, value in zip(("B vs +Aug","Add G","Add L","Add T"), (1,-1,-2,-3)):
            pair = d[d.Contrast == label]
            self.assertEqual(len(pair), 15)
            self.assertTrue((pair.AUC == value).all() and (pair.AP == -value).all())
        with self.assertRaises(ValueError):
            paired_deltas(frame.iloc[1:])
