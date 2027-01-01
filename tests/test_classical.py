import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.classical import MODELS, refit_classical, score_models, validate_classical
from src.stability import fixed_folds


class ClassicalTests(unittest.TestCase):
    def setUp(self):
        self.y = (np.arange(100) % 4 == 0).astype(int)
        self.x = np.random.default_rng(4).normal(size=(100, 4))
        self.x[:, 0] += 2 * self.y
        self.splits = fixed_folds(self.y)

    @staticmethod
    def fake_scores(x, y, query, seed):
        return {k: (query[:, 0] > 1).astype(float) for k in MODELS}

    def test_fit_subsets_and_fold_seeds(self):
        for fit_only in (False, True):
            with patch("src.classical.score_models", side_effect=self.fake_scores) as score:
                folds, cv = validate_classical(self.x, self.y, self.splits, 3407, fit_only=fit_only)
            self.assertEqual((len(folds), len(cv)), (15, 3))
            self.assertEqual(cv.loc[cv.Model == "K-means", "Cut"].item(), .5)
            for f, (fit, monitor, out) in enumerate(self.splits, 1):
                train, labels, target, seed = score.call_args_list[f-1].args
                ids = fit if fit_only else np.sort(np.r_[fit, monitor])
                np.testing.assert_array_equal(train, self.x[ids])
                np.testing.assert_array_equal(labels, self.y[ids])
                np.testing.assert_array_equal(target, self.x[out])
                self.assertEqual(seed, 3407 + f)

    def test_invalid_splits_and_thresholds(self):
        with patch("src.classical.score_models", side_effect=self.fake_scores):
            for splits in (self.splits[:-1], self.splits + self.splits[:1]):
                with self.assertRaises(ValueError):
                    validate_classical(self.x, self.y, splits, 2026)
            _, cv = validate_classical(self.x, self.y, self.splits, 2026, fit_only=True)
            with self.assertRaises(ValueError):
                refit_classical(cv, self.x, self.y, self.x, self.y)

    def test_full_refit_seed_and_frozen_cut(self):
        with patch("src.classical.score_models", side_effect=self.fake_scores) as score:
            cv = pd.DataFrame(dict(Model=list(MODELS), Seed=7919, FitN=80, Cut=[.5, 0, .6]))
            test = refit_classical(cv, self.x, self.y, self.x[:20], self.y[:20])
            self.assertEqual(score.call_count, 1)
            self.assertEqual(score.call_args.args[-1], 7919)
            self.assertEqual(test.loc[test.Model == "SVM", "FP"].item(), 15)
            self.assertTrue((test[["TN", "FP", "FN", "TP"]].sum(axis=1) == 20).all())

    def test_scores_and_deterministic_svm(self):
        a = score_models(self.x[:80], self.y[:80], self.x[80:], 2026)
        b = score_models(self.x[:80], self.y[:80], self.x[80:], 3407)
        np.testing.assert_array_equal(a["SVM"], b["SVM"])
        self.assertEqual(tuple(a), MODELS)
        for scores in a.values():
            self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertFalse(np.array_equal(a["Random forest"], b["Random forest"]))
