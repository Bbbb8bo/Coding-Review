"""D1 independent adapter, gradient, perturbation and checkpoint checks on CPU fixtures."""
import torch
import random
import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
import math
from temporal_review.public_batch import split_windows,shuffle_prefix,iter_batches
from temporal_review.public_models import (ModelSpec,Predictor,optimizer_for,objective,save_fixture,restore_fixture,state_hash)
from temporal_review import simvp_lite
from temporal_review.trainer import make_model

FAMILIES=('convlstm','simvp_lite_v1')
def spec(f='simvp_lite_v1',w=2):
    return ModelSpec(f,w,2024,'fixture','a'*64,'b'*64,0.2)
def fixtures(n=3):
    frames=torch.rand((n,20,1,64,64),generator=torch.Generator().manual_seed(213))
    ids=[f'fixture-{i}' for i in range(n)]
    return frames,ids
def batch(n=3):return split_windows(*fixtures(n))
def update(net,opt,x,y):
    net.train()
    opt.zero_grad(set_to_none=True)
    logits,p=net.forward_with_logits(x)
    loss=objective(logits,y)
    loss.backward()
    assert torch.isfinite(loss) and all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    opt.step()
    return loss.item()
def assert_opt_equal(opt,opt2):
    a,b=opt.state_dict(),opt2.state_dict()
    assert a["param_groups"]==b["param_groups"] and a['state'].keys()==b['state'].keys()
    for k,x in a['state'].items():
        assert x.keys()==b['state'][k].keys()
        for name,v in x.items():assert torch.equal(v,b['state'][k][name])
class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_invalid_spec(self):
        for change in (dict(window=True),dict(window=2.0),dict(window=5),dict(window=10,family='simvp_native2'),dict(family='guess'),dict(dataset='test'),dict(seed=True),dict(config_sha256='x'),dict(train_mean=1.0),dict(train_mean=0.0),dict(train_mean=float('nan'))):
            with self.assertRaises(ValueError):replace(spec(),**change)

    def test_matches_frozen_initialization(self):
        for f in FAMILIES:
            before=torch.get_rng_state().clone();py=random.getstate()
            a=Predictor(replace(spec(f),train_mean=None))
            self.assertTrue(torch.equal(torch.get_rng_state(),before))
            self.assertEqual(random.getstate(),py)
            ref=simvp_lite.make_model(seed=2024) if f==FAMILIES[1] else make_model(seed=2024)
            self.assertEqual(state_hash(a.net),state_hash(ref))

    def test_loss_and_history_only(self):
        frames,ids=fixtures()
        _,x10,x2,y=split_windows(frames,ids)
        frames[:,10:]=1.-frames[:,10:]
        _,xx10,xx2,yy=split_windows(frames,ids)
        self.assertFalse(torch.equal(y,yy))
        for f in FAMILIES:
            for w,x,other,modified in [(2,x2,x10,xx2),(10,x10,x2,xx10)]:
                a=Predictor(spec(f,w)).eval()
                with torch.inference_mode():
                    l,p=a.forward_with_logits(x)
                    self.assertTrue(torch.equal(p,a(modified)))
                    self.assertTrue(torch.equal(p,l.sigmoid()))
                    ref=(l.double().clamp_min(0)-y.double()*l.double()+torch.log1p(torch.exp(-l.double().abs()))).mean()
                    self.assertLess(abs(objective(l,y).item()-ref.item()),1e-6)
                    self.assertEqual(p.shape,y.shape)
                    with self.assertRaises(ValueError):a(other)
                    with self.assertRaises(ValueError):objective(l,y[:,:8])
                    with self.assertRaises(ValueError):objective(l,y+2)
                    for bad in (x.double(),x+2,x*float('nan'),x[:0]):
                        with self.assertRaises((ValueError,RuntimeError)):a(bad)

    def test_capacity_gradients_and_both_windows(self):
        _,long,short,y=batch(2)
        for f in FAMILIES:
            a,b=Predictor(spec(f,2)),Predictor(spec(f,10))
            self.assertEqual(state_hash(a),state_hash(b))
            self.assertTrue(all(p.data_ptr()!=q.data_ptr() for p,q in zip(a.parameters(),b.parameters(),strict=True)))
            oa,ob=optimizer_for(a),optimizer_for(b)
            orig=state_hash(b)
            for model,opt,x in [(a,oa,short),(b,ob,long)]:
                x=x.detach().requires_grad_()
                self.assertEqual(state_hash(b),orig)
                update(model,opt,x,y)
                self.assertTrue(bool((x.grad.abs().sum((0,2,3,4))>0).all()))
                self.assertNotEqual(state_hash(model),orig)
                if f==FAMILIES[1]:
                    self.assertEqual(model.capacity()['total'],125697)
                    g=model.net.temporal_in.weight.grad
                    self.assertEqual(int(g[:,:136].count_nonzero())==0,model.spec.window==2)
                    self.assertGreater(int(g[:,136:].count_nonzero()),0)
            self.assertNotEqual(state_hash(a),state_hash(b))

    def test_reduced_t2_equal_computation(self):
        a,b=Predictor(spec()).eval(),Predictor(spec('simvp_native2')).eval()
        self.assertEqual(a.capacity()['reachable_upper_bound'],b.capacity()['total'])
        self.assertEqual(b.capacity()['total'],119169)
        with torch.inference_mode():
            for x in [batch(2)[2],torch.zeros(1,2,1,64,64),torch.ones(1,2,1,64,64)]:
                l,p=a.forward_with_logits(x);z,q=b.forward_with_logits(x)
                torch.testing.assert_close(l,z,atol=2e-6,rtol=1e-6)
                torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-6)

    def test_resume_full_trajectory(self):
        _,x10,x2,y=batch(2)
        for f,w in [(f,w) for f in FAMILIES for w in [2,10]]+[('simvp_native2',2)]:
            x=x2 if w==2 else x10
            m=Predictor(spec(f,w));opt=optimizer_for(m)
            update(m,opt,x,y)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'fixture.pt'
                h=save_fixture(p,m,opt,1)
                with self.assertRaises(FileExistsError):save_fixture(p,m,opt,1)
                for change in (dict(seed=2025),dict(manifest_sha256='c'*64),dict(config_sha256='d'*64),dict(train_mean=0.3),dict(dataset='KTH')):
                    with self.assertRaises(ValueError):restore_fixture(p,h,replace(m.spec,**change),1)
                if f in FAMILIES:
                    with self.assertRaises(ValueError):restore_fixture(p,h,replace(m.spec,window=12-w),1)
                with self.assertRaises(ValueError):restore_fixture(p,h,m.spec,2)
                with self.assertRaises(ValueError):restore_fixture(p,'f'*64,m.spec,1)
                with self.assertRaises(ValueError):save_fixture(p,m,optimizer_for(Predictor(m.spec)),1)
                n,other=restore_fixture(p,h,m.spec,1)
                self.assertEqual(state_hash(m),state_hash(n))
                assert_opt_equal(opt,other)
                left=update(m,opt,x[:1],y[:1]);right=update(n,other,x[:1],y[:1])
                self.assertEqual(left,right)
                self.assertEqual(state_hash(m),state_hash(n))
                assert_opt_equal(opt,other)
                p.write_bytes(p.read_bytes()[:-1])
                with self.assertRaises(ValueError):restore_fixture(p,h,m.spec,1)

    def test_eval_batch_order_and_static(self):
        frames,ids=fixtures(5)
        _,long,_,_=split_windows(frames,ids)
        perm=torch.stack([torch.stack([torch.roll(torch.arange(8),1+(j+i)%7) for i in range(5)]) for j in range(5)])
        out=shuffle_prefix(long,perm)
        for i in range(5):
            for j in range(5):
                self.assertTrue(torch.equal(out[i,j],torch.cat([long[i,perm[i,j]],long[i,8:]])))
        for f in FAMILIES:
            m=Predictor(spec(f,10)).eval()
            initial=state_hash(m)
            with torch.inference_mode():
                a=m(long)
                b=torch.cat([m(x) for _,x,_,_ in iter_batches(frames,ids,2)])
                torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(a,m(long.flip(0)).flip(0),atol=1e-6,rtol=1e-6)
                self.assertEqual(initial,state_hash(m))

if __name__=='__main__':unittest.main()
