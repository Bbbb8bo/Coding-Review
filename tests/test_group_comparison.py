"""Artificial arithmetic checks, no study data."""
import unittest
import itertools
import numpy as np
from temporal_review.group_comparison import stability, selection, decision_terms


class PairedChecks(unittest.TestCase):
    classes = ['a','b']
    ids = [('a',1),('a',2),('b',1),('b',2),('b',3)]

    def test_unequal_counts_and_paired_signs(self):
        f=np.full(5,0.8)
        s=np.tile([0.2,0.2,0.6,0.6,0.6],(3,1)).T
        l=s-0.05
        r=stability(self.ids,self.classes,f,s,l)
        self.assertTrue(r['stable_positive'])
        for key in ['mean','lower','scaled_lower']:
            np.testing.assert_allclose(r[key],[0.4,0.45,0.05])
        order=np.array([4,0,2,3,1])
        self.assertEqual(stability([self.ids[i] for i in order],list(reversed(self.classes)),
                                   f[order],s[order],l[order]),r)

    def test_one_group_or_missing_class(self):
        risk=np.ones((5,3))/4
        out=stability(self.ids[:3],self.classes,np.ones(3),risk[:3],risk[:3]/2)
        self.assertFalse(out['resampled'])
        self.assertIsNone(out['stable_positive'])
        with self.assertRaises(ValueError):
            stability(self.ids[:2],self.classes,np.ones(2),risk[:2],risk[:2])
        with self.assertRaises(ValueError):
            stability(self.ids[:-1]+[self.ids[0]],self.classes,np.ones(5),risk,risk)
        with self.assertRaises(ValueError):
            stability(self.ids,self.classes,np.ones(5),risk.T,risk)

    def test_shared_draws_and_seed_sign_guard(self):
        f=np.full(5,0.9)
        s=np.repeat(np.array([[0.5,0.7,0.7]]),5,axis=0)
        l=np.repeat(np.array([[0.51,0.3,0.3]]),5,axis=0)
        r=stability(self.ids,self.classes,f,s,l)
        self.assertGreater(min(r['lower']),0)
        self.assertFalse(r['stable_positive'])
        bad=s.copy()
        bad[0,0]=np.nan
        with self.assertRaises(ValueError):
            stability(self.ids,self.classes,f,bad,l)

    def test_decision_identity_and_tie(self):
        for s,g,y in itertools.product([-0.2,0,0.05,0.14], repeat=3):
            x=decision_terms(s,g,y,1.0)
            self.assertAlmostEqual(x['loss'],x['zero_loss']+x['margin_delta']+x['proxy_delta'])
            self.assertEqual(x['probe'],int(s>0.05))
        self.assertTrue(decision_terms(0.05,0.08,0.12,1.0)['miss'])
        self.assertLess(decision_terms(0.1,0,0.1,1.0)['proxy_delta'],0)

    def test_average_mse_before_decision(self):
        # Averaging predictions first would give zero MSE and a different choice.
        target=0.5
        draws=np.tile((np.array([0,0,0.5,1,1])-target)**2,(5,3,1))
        q=selection(self.ids,self.classes,np.ones(5),np.ones((5,3))*0.2,np.zeros((5,3)),draws)
        np.testing.assert_allclose(q['shuffle'],[0.2]*3)
        self.assertEqual(q['a_shuffle'],[1]*3)

    def test_exact_small_stratum(self):
        # Two groups give sample means 0, 0.1, 0.2 for the first action.
        # The other action always has mean 0.2. The lower quantile is on the lower atom.
        f=np.ones(5)
        s=np.full((5,3),0.6)
        l=np.full((5,3),0.4)
        l[0]=0.6
        x=stability(self.ids,self.classes,f,s,l)
        self.assertAlmostEqual(x['lower'][2],0.1)
        self.assertAlmostEqual(x['scaled_lower'][2],(0.3-0.1*np.sqrt(2))/2)
