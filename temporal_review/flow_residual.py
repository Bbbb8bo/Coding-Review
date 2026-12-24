"""Common two-frame flow plus a separately initialized SimVP-Lite residual."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from .public_models import ModelSpec, Predictor, need, state_hash
from .short_window import native_scale
from .baselines import predict_two_frame_horn_schunck


def permutations(path, stream, count, exclude=()):
    """Sample distinct index permutations. Pixel ties are retained."""
    need(type(path) is str and path and type(stream) is str and stream, "permutation key")
    banned = set(exclude)
    banned.add(tuple(range(8)))
    need(type(count) is int and 1 <= count <= 100 and len(banned) <= 1000, "draw size")
    seed = hashlib.sha256(f"ucf-v1|{stream}|{path}".encode("utf8")).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed[:8], "big")))
    result = []
    while len(result) < count:
        item = tuple(int(x) for x in rng.permutation(8))
        if item not in banned:
            result.append(item)
            banned.add(item)
    return tuple(result)


def flow_from_history(history):
    need(isinstance(history, np.ndarray) and history.dtype == np.uint8 and
         history.ndim == 5 and history.shape[1:] == (10, 1, 64, 64), "history, no future")
    tail = history[:, -2:].astype(np.float32) / np.float32(255)
    return predict_two_frame_horn_schunck(tail)


class FlowResidual(torch.nn.Module):
    """Forward requires a history of the model's exact length and its frozen flow forecast."""

    def __init__(self, window, seed, *, dataset="fixture",
                 manifest_sha256="0"*64, config_sha256="0"*64):
        super().__init__()
        need(type(window) is int and window in (2, 10), "window")
        need(type(seed) is int and 0 <= seed < 2**63, "seed")
        # This initial backbone is data-free. Provenance is carried in the
        # immutable model spec, while pixels are supplied only to forward().
        spec = ModelSpec("simvp_lite_v1", window, seed, dataset,
                         manifest_sha256, config_sha256)
        self.spec = spec
        base = Predictor(spec)
        self.net = (native_scale(spec, state_hash(base)) if window == 2 else base).net
        self.window = window
        with torch.no_grad():
            self.net.output_head.weight.zero_()
            self.net.output_head.bias.zero_()

    def forward(self, observed, flow):
        need(observed.ndim == 5 and observed.shape[1:] == (self.window, 1, 64, 64),
             "observed frames")
        need(observed.dtype == flow.dtype == torch.float32 and
             observed.device == flow.device and not flow.requires_grad, "flow type")
        need(flow.shape == (len(observed), 10, 1, 64, 64), "flow shape")
        need(torch.isfinite(flow).all() and flow.min() >= 0 and flow.max() <= 1, "flow range")
        residual, _ = self.net.forward_with_logits(observed)
        raw = flow + residual
        need(torch.isfinite(raw).all(), "non-finite forecast")
        return raw

    def predict(self, observed, flow):
        return self(observed, flow).clamp(0, 1)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                             weight_decay=0.01, foreach=False)


def step(model, opt, x, offset, y, *, inspect=False):
    need(y.shape == offset.shape and y.dtype == torch.float32 and y.device == x.device, "target")
    model.train()
    opt.zero_grad(set_to_none=True)
    raw = model(x, offset)
    objective = torch.nn.functional.mse_loss(raw, y)
    need(torch.isfinite(objective), "objective")
    objective.backward()
    norms = None
    if inspect:
        values = {k: float(p.grad.norm()) for k,p in model.named_parameters() if p.requires_grad}
        need(all(np.isfinite(x) for x in values.values()), "invalid gradient")
        norms = {label: float(sum(v*v for k,v in values.items()
                      if ("output_head" in k) == head)**0.5)
                 for label,head in (("head", True), ("body", False))}
    opt.step()
    return norms
