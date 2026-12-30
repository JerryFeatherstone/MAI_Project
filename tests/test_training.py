import unittest
import numpy as np
import torch
from src.training import EarlyStop, learning_rate, train_run


class TrainTests(unittest.TestCase):
    def test_patience_and_absolute_minimum(self):
        stop = EarlyStop(patience=3)
        for i, val in enumerate([1., .5, .6, .4999], 1):
            self.assertFalse(stop.update(i, val))
        self.assertTrue(stop.update(5, .52))
        self.assertEqual(stop.epoch, 4)
        with self.assertRaises(ValueError):
            stop.update(6, np.nan)

    def test_lr_and_label_isolation(self):
        self.assertAlmostEqual(learning_rate(14, 80), .002)
        self.assertAlmostEqual(learning_rate(80, 80), .0001)
        with self.assertRaises(ValueError):
            train_run(None, None, None, None, None, None, 1, 80,
                      validation_y=[1], selected_epoch=15)
