import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.dual import FiLM, tile_views
from src.dual_c import make_model, predict, train_stage
from src.stability import CONFIGS, fixed_folds, validate_seed, refit_all


class FiLMTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        raw = torch.randint(0, 141, (20, 2, 40, 16, 16), dtype=torch.uint8)
        raw[:,1] = (raw[:,1] > 100).byte()
        self.tiles = tile_views(raw, 4)
        self.x = torch.randn(20,22)
        self.y = (np.arange(20)%4==0).astype(int)

    def test_neutral_and_bounded_affine(self):
        layer = FiLM(22,12)
        x = torch.randn(20,12,3,4,5)
        self.assertTrue(torch.equal(layer(x,self.x), x))
        with torch.no_grad():
            layer.affine.weight[0,0] = 100
            layer.affine.weight[13,1] = -100
        t = torch.ones_like(self.x)
        t[0] = 0
        z = layer(x,t)
        self.assertTrue(torch.equal(z[0],x[0]))
        torch.testing.assert_close(z[1:,0],1.5*x[1:,0])
        torch.testing.assert_close(z[1:,1],x[1:,1]-.5)
        torch.testing.assert_close(z[:,2:],x[:,2:])

    def test_matched_initialization_and_bypass(self):
        for guidance in ("Original","Aux"):
            torch.manual_seed(2026)
            ref = make_model("B Residual",22,guidance=guidance).eval()
            rng = torch.get_rng_state()
            torch.manual_seed(2026)
            net = make_model("B Residual",22,guidance=guidance,film=True).eval()
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for key,w in ref.state_dict().items():
                self.assertTrue(torch.equal(w,net.state_dict()[key]))
            self.assertIsNot(net.head_view.film,net.lesion.film)
            base = ref(self.tiles,self.x)
            self.assertTrue(torch.equal(net(self.tiles,self.x),base))
            with torch.no_grad():
                net.head_view.film.affine.weight.fill_(.2)
            self.assertFalse(torch.equal(net(self.tiles,self.x),base))
            self.assertTrue(torch.equal(net(self.tiles,self.x,use_film=False),base))

    def test_branch_gradients(self):
        net = make_model("B Residual",22,film=True,guidance="Aux")
        _,g,l = net(self.tiles,self.x,return_aux=True)
        for output, branch, other in ((g,net.head_view,net.lesion),(l,net.lesion,net.head_view)):
            net.zero_grad(set_to_none=True)
            output.sum().backward(retain_graph=True)
            grad = branch.film.affine.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(),0)
            self.assertIsNone(other.film.affine.weight.grad)
            self.assertIsNone(net.tab[0].weight.grad)

    def test_train_refit_and_diagnostics(self):
        bank = torch.stack([self.tiles]*2,1)
        x = self.x.numpy()
        model,scaler,_,_ = train_stage("B Residual",self.tiles,bank,x,self.y,np.arange(16),
                                       2026,film=True,epochs=1)
        np.testing.assert_allclose(scaler.mean_,x[:16].astype(float).mean(0))
        on = predict(model,scaler,self.tiles,np.arange(16,20),x)
        off = predict(model,scaler,self.tiles,np.arange(16,20),x,use_film=False)
        self.assertGreater(np.abs(on-off).sum(),0)
        opts = dict(configs={"GLT":CONFIGS["GLT"]},film=True,guidance="Aux")
        with patch("src.stability.train_stage",return_value=(model,scaler,1,[(1,.001,.4,.6)])) as fit:
            folds,_,cv = validate_seed(2026,fixed_folds(self.y),self.tiles,bank,x,self.y,**opts)
            self.assertTrue((folds.MeanAbsScoreChange>0).all())
            self.assertTrue(folds.OffAUC.between(0,1).all())
            refit_all(cv,self.tiles,bank,x,self.y,self.tiles,x,self.y,**opts)
            self.assertEqual(fit.call_count,6)
            self.assertTrue(all(c.kwargs["film"] and c.kwargs["guidance"]=="Aux"
                                for c in fit.call_args_list))

    def test_requires_three_sources(self):
        for s in ("GL","LT","GT","T"):
            with self.assertRaises(ValueError):
                make_model("B Residual",22,sources=s,film=True)
