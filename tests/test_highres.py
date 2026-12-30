import unittest

import numpy as np
import torch

from src.highres import encode, FULL, LOCAL, SIDE, lesion_volume
from src.dual import DualFusion, tile_views


class HighResolutionTests(unittest.TestCase):
    def test_native_view_and_single_slice(self):
        mask = np.zeros((300, 300, 1), bool)
        mask[140:160, 140:160] = True
        ct = np.where(mask, 73, 34).astype("int16")
        packed = encode(ct, mask, np.array([.5, .5, 5.]))
        self.assertEqual(packed.shape, (2, FULL+LOCAL, SIDE, SIDE))
        for k in (FULL//2, FULL+LOCAL//2):
            self.assertEqual(packed[0, k, 128, 128], 93)
            self.assertEqual(packed[1, k, 128, 128], 1)
        self.assertEqual((packed[1].sum((1, 2)) > 0).sum(), 2)
        np.testing.assert_array_equal(packed[1, FULL+LOCAL//2], mask[22:278, 22:278, 0])

    def test_both_ends_of_large_roi_retained(self):
        mask = np.zeros((328, 282, 24), bool)
        mask[0, 0, 0] = mask[-1, -1, -1] = True
        volume = lesion_volume(np.zeros_like(mask, dtype=float), mask, np.array([.6, .6, 5.]))
        self.assertTrue(volume[1, 0, :12, :32].any())
        self.assertTrue(volume[1, -1, -12:, -32:].any())

    def test_tiles_and_flip_preserve_every_pixel(self):
        image = torch.randint(0, 141, (2, 2, 40, 32, 32), dtype=torch.uint8)
        image[:, 1] %= 2
        tiles = tile_views(image)
        torch.testing.assert_close(tiles.flip((2, 5)), tile_views(image.flip(-2)))
        restored = tiles.permute(0,4,1,2,5,3,6).reshape(image.shape).float()
        torch.testing.assert_close(restored[:, 0] + 70, image[:, 0].float())
        torch.testing.assert_close(restored[:, 1] / 70, image[:, 1].float())
        model = DualFusion(22)
        loss = model(tiles, torch.randn(2,22)).mean()
        loss.backward()
        for encoder in (model.head_view, model.lesion):
            self.assertGreater(encoder.project.weight.grad.abs().sum().item(), 0)
