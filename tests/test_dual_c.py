import unittest
import numpy as np
import torch

from src.dual import tile_views
from src.dual_c import (make_model, train_batches, warm_cosine, balanced_focal,
                        translated, train_stage, predict, STAGES)


class ControlledTrainingTests(unittest.TestCase):
    def test_physical_shift_and_border(self):
        raw = np.zeros((2,40,16,16),dtype=np.uint8)
        raw[:,:,6,7] = 1
        view = translated(raw, [(1,-1),(2,-2)])
        np.testing.assert_array_equal(view[0],view[1])
        self.assertTrue(view[0,:24,7,6].all())
        self.assertTrue(view[0,24:,8,5].all())
        self.assertEqual(view.sum(),raw.sum())
        raw[:,0,15,12] = 1
        np.testing.assert_array_equal(translated(raw, [(1,-1),(2,-2)]),raw)

    def test_stratified_no_repeats(self):
        for n in (128,160,200):
            labels = (torch.arange(n)%4==0).float()
            batches = list(train_batches(labels,True,torch.Generator().manual_seed(4)))
            self.assertEqual(sorted(torch.cat(batches).tolist()),list(range(n)))
            for b in batches:
                self.assertEqual(labels[b].sum().item()*4,len(b))

    def test_focal_and_schedule(self):
        logits = torch.tensor([0.,0.,100.,-100.],requires_grad=True)
        balanced_focal(logits,torch.tensor([0.,1.,0.,1.]),3.).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertAlmostEqual(float(-logits.grad[1]/logits.grad[0]),3.,places=5)
        self.assertAlmostEqual(warm_cosine(1),.0001)
        self.assertAlmostEqual(warm_cosine(4),.001)
        self.assertAlmostEqual(warm_cosine(32),.00005)
        self.assertEqual(warm_cosine(40),warm_cosine(32))

    def test_depth_and_all_branches(self):
        for n in STAGES:
            net = make_model(n,22)
            conv = net.head_view.spatial[0]
            self.assertEqual(conv.stride[0],1 if n in STAGES[-2:] else 2)
            self.assertEqual(net.lesion.spatial[0].stride,conv.stride)
            self.assertEqual(net.tab[0].in_features,22)

    def test_refit_and_leakage_guard(self):
        torch.set_num_threads(2)
        tiles = tile_views(torch.randint(0,2,(12,2,40,16,16),dtype=torch.uint8),4)
        bank = torch.stack([tiles,tiles],1)
        X = np.arange(12*22,dtype=float).reshape(12,22)
        y = (np.arange(12)%4==0).astype(int)
        fit = np.arange(8)
        with self.assertRaises(ValueError):
            train_stage("+Balance",tiles,bank,X,y,fit,99,monitor=[7,9])
        model,scaler,epoch,history = train_stage("+Balance",tiles,bank,X,y,fit,99,epochs=1)
        np.testing.assert_allclose(scaler.mean_,X[fit].mean(0))
        self.assertEqual((epoch,history),(1,[]))
        self.assertEqual(predict(model,scaler,tiles,np.arange(8,12),X).shape,(4,))
