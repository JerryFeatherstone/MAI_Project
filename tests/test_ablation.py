import unittest

import numpy as np
import torch

from src.dual import DualFusion, PairedViews, tile_views
from src.fullplane import full_tiles


class AblationTests(unittest.TestCase):
    def test_native_plane_and_ends(self):
        # Distinguish neighbouring pixels, including high-frequency structure.
        grid = np.indices((512, 512)).sum(0) % 2
        ct = np.broadcast_to((10 + 80*grid)[:, :, None], (512, 512, 24))
        mask = np.zeros(ct.shape, dtype=bool)
        mask[0, 0, 0] = mask[-1, -1, -1] = True
        tiles = full_tiles(ct, mask)
        restored = tiles.transpose(0, 3, 1, 4, 2, 5).reshape(24, 2, 512, 512)
        np.testing.assert_array_equal(restored[:, 0], ct.transpose(2,0,1) - 50)
        np.testing.assert_array_equal(restored[:, 1], mask.transpose(2,0,1)*70)

    def test_paired_indexing_flip_and_shapes(self):
        raw = torch.randint(0, 141, (4, 2, 40, 32, 32), dtype=torch.uint8)
        raw[:,1] %= 2
        for side, p, q in [(32,8,8), (64,8,8), (32,4,4), (64,8,4)]:
            head = raw[:,:,:24].repeat(1,1,1,side//32,side//32)
            local = raw[:,:,24:]
            pair = PairedViews(tile_views(head,p),tile_views(local,q),[1,3,0])
            a,b = pair.batch([1,2], torch.tensor([True,False]))
            for v, r, k in [(a,head,p),(b,local,q)]:
                torch.testing.assert_close(v[:1], tile_views(r[3:4].flip(-2), k))
                torch.testing.assert_close(v[1:], tile_views(r[:1], k))
            net = DualFusion(22,p,q)
            self.assertEqual(net((a,b),torch.randn(2,22)).shape,(2,))

    def test_equal_baseline_scores(self):
        raw = torch.randint(0, 141, (2, 2, 40, 32, 32), dtype=torch.uint8)
        raw[:, 1] %= 2
        old = tile_views(raw)
        pair = PairedViews(old[:,:24], old[:,24:], [0,1])
        model = DualFusion(22).eval()
        x = torch.randn(2,22)
        with torch.no_grad():
            torch.testing.assert_close(model(old,x), model(pair.batch([0,1]),x))
