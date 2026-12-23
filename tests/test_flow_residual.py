"""The loss is computed before clipping. Model selection scores clipped predictions."""
import io
import unittest

import numpy as np
import torch

from temporal_review.flow_residual import (FlowResidual, flow_from_history, permutations,
                                            optimizer, step)
from temporal_review.public_models import state_hash


class FlowCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        rng = np.random.default_rng(441)
        cls.h = rng.integers(0, 256, (2,10,1,64,64), dtype=np.uint8)
        cls.x = torch.from_numpy(cls.h).float()/255
        cls.y = cls.x.flip(1).clone()
        cls.f = torch.from_numpy(flow_from_history(cls.h))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_no_future_or_early_input_to_flow(self):
        other = self.h.copy()
        other[:,:8] = 0
        np.testing.assert_array_equal(self.f.numpy(), flow_from_history(other))
        with self.assertRaises(ValueError):
            flow_from_history(np.tile(other,(1,2,1,1)))
        m = FlowResidual(2,2024)
        with self.assertRaises(ValueError):
            m(self.x,self.f)
        with self.assertRaises(ValueError):
            m(self.x[:,-2:],self.f.clone().requires_grad_())

    def test_independent_index_streams(self):
        p = "fixture"
        a = permutations(p,"main",5)
        self.assertEqual(a, permutations(p,"main",5))
        self.assertNotEqual(a,permutations(p,"r00",5))
        draw = permutations(p,"ref",100,exclude=a)
        self.assertFalse(set(a)&set(draw))
        self.assertEqual(len(set(draw)),100)
        for z in a+draw:
            self.assertEqual(sorted(z),list(range(8)))
            self.assertNotEqual(z, tuple(range(8)))

    def test_pair(self):
        for seed in [2024,2025,2026]:
            a,b = FlowResidual(2,seed),FlowResidual(10,seed)
            self.assertFalse({p.data_ptr() for p in a.parameters()} &
                             {p.data_ptr() for p in b.parameters()})
            for m in (a,b):
                self.assertEqual(sum(p.numel() for p in m.parameters()),119169 if m is a else 125697)
                x = self.x[:,-m.window:].clone()
                self.assertTrue(torch.equal(m.predict(x,self.f), self.f))
                opt = optimizer(m)
                first = step(m,opt,x,self.f,self.y,inspect=True)
                second = step(m,opt,x,self.f,self.y,inspect=True)
                self.assertTrue(first["head"]>0 and first["body"]==0 and second["body"]>0)
                self.assertNotEqual(state_hash(m), state_hash(FlowResidual(m.window,seed)))

    def test_resume_from_exact_optimizer_state(self):
        for w in (2,10):
            m = FlowResidual(w,2024)
            x = self.x[:,-w:].clone()
            opt = optimizer(m)
            step(m,opt,x,self.f,self.y)
            stream = io.BytesIO()
            torch.save((m.state_dict(),opt.state_dict()), stream)
            step(m,opt,x.flip(0),self.f.flip(0),self.y.flip(0))
            alt = FlowResidual(w,2024)
            other = optimizer(alt)
            stream.seek(0)
            ms,os = torch.load(stream,weights_only=True)
            alt.load_state_dict(ms)
            other.load_state_dict(os)
            step(alt,other,x.flip(0),self.f.flip(0),self.y.flip(0))
            self.assertEqual(state_hash(m), state_hash(alt))
            self.assertTrue(torch.equal(m.predict(x,self.f),alt.predict(x,self.f)))

    def test_clipping_is_separate(self):
        m = FlowResidual(2,2025)
        with torch.no_grad():
            m.net.output_head.bias.fill_(1.25)
            x = self.x[:,-2:].clone()
            self.assertTrue((m(x,self.f)>1).all())
            self.assertTrue((m.predict(x,self.f)==1).all())
