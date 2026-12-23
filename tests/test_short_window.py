"""No videos, archived weights or CUDA required."""
import math
import unittest
from dataclasses import replace

import torch

from temporal_review.public_models import ModelSpec, Predictor, state_hash
from temporal_review.short_window import native_scale, project_short


class ShortWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.spec = ModelSpec("simvp_lite_v1", 2, 2024, "fixture", "a"*64, "b"*64, 0.4)

    def test_projection_uses_current_weights_and_independent_storage(self):
        original = Predictor(self.spec)
        with torch.no_grad():
            original.net.temporal_in.bias.add_(0.05)
        before = state_hash(original)
        net = project_short(original)
        self.assertEqual(sum(t.numel() for t in net.parameters()), 119169)
        self.assertTrue(original.training and not net.training)
        a = {p.untyped_storage().data_ptr() for p in original.parameters()}
        b = {p.untyped_storage().data_ptr() for p in net.parameters()}
        self.assertTrue(a.isdisjoint(b))
        gen = torch.Generator().manual_seed(550)
        with torch.no_grad():
            for size in (1, 8):
                x = torch.rand(size, 2, 1, 64, 64, generator=gen)
                y, p = original.forward_with_logits(x)
                z, q = net.forward_with_logits(x)
                torch.testing.assert_close(y, z, atol=1e-4, rtol=0)
                torch.testing.assert_close(p, q, atol=1e-5, rtol=0)
            net.net.output_head.bias.zero_()
        self.assertEqual(before, state_hash(original))

    def test_unchanged_non_mixer_and_rescaled_active_draws(self):
        for seed in (2024, 2025, 2026):
            spec = replace(self.spec, seed=seed)
            p = Predictor(spec)
            before = torch.get_rng_state()
            n = native_scale(spec, state_hash(p))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(n.training and all(t.requires_grad for t in n.parameters()))
            self.assertNotEqual(state_hash(n), state_hash(project_short(p)))
            for name, weight in p.state_dict().items():
                if name == "net.temporal_in.weight":
                    weight = weight[:, 136:] * math.sqrt(5)
                elif name == "net.temporal_in.bias":
                    weight = weight * math.sqrt(5)
                self.assertTrue(torch.equal(n.state_dict()[name], weight), name)

    def test_reject_changed_digest_spec_and_invalid_state(self):
        p = Predictor(self.spec)
        with torch.no_grad():
            p.net.temporal_in.bias.add_(1.)
        with self.assertRaises(ValueError):
            native_scale(self.spec, state_hash(p))
        for invalid in [replace(self.spec, window=10), replace(self.spec, family="simvp_native2")]:
            with self.assertRaises(ValueError):
                native_scale(invalid, state_hash(p))
            with self.assertRaises(ValueError):
                project_short(Predictor(invalid))
        with torch.no_grad():
            p.net.output_head.bias.fill_(float("nan"))
        with self.assertRaises(ValueError):
            project_short(p)

    def test_training_entry_must_receive_initial_state(self):
        p = Predictor(self.spec)
        n = native_scale(self.spec, state_hash(p))
        restored = Predictor(n.spec)
        self.assertNotEqual(state_hash(n), state_hash(restored))
        restored.load_state_dict(n.state_dict(), strict=True)
        self.assertEqual(state_hash(n), state_hash(restored))


if __name__ == "__main__":
    unittest.main()
