import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.evaluation import bootstrap_auc, choose_cut, evaluate, orient_clusters


class MetricTests(unittest.TestCase):
    y = np.array([0, 0, 0, 1, 1])

    def test_cluster_mapping_is_invariant_to_cluster_ids(self):
        self.assertEqual(orient_clusters(self.y, self.y), 1)
        self.assertEqual(orient_clusters(1-self.y, self.y), 0)

    def test_threshold_and_matrix(self):
        s = np.array([.19, .20, .21, .22, .75])
        t = choose_cut(self.y, s)
        result, matrix = evaluate(self.y, s, t)
        self.assertEqual(result["BAcc"], 1.)
        np.testing.assert_array_equal(matrix, [[3, 0], [0, 2]])
        self.assertEqual(balanced_accuracy_score(self.y, s >= t), result["BAcc"])

    def test_tied_ranks(self):
        np.testing.assert_allclose(bootstrap_auc(self.y, np.ones(5), 4), [.5, .5])
        np.testing.assert_allclose(bootstrap_auc(self.y, self.y, 4), [1, 1])
