"""Two different uses of a compact temporal mixer in the short SimVP-Lite model."""

from dataclasses import replace
from math import sqrt

import torch

from .public_models import ModelSpec, Predictor, need, state_hash


def _padded_short(spec: ModelSpec) -> None:
    need(type(spec) is ModelSpec and spec.family == "simvp_lite_v1" and spec.window == 2,
         "expected the original two-frame SimVP-Lite specification")


def project_short(model: Predictor) -> Predictor:
    """Copy a padded FP32 model on CPU to independent two-slot storage for inference."""
    _padded_short(model.spec)
    source = model.state_dict()
    need(all(t.device.type == "cpu" and t.dtype == torch.float32 and torch.isfinite(t).all()
             for t in source.values()), "expected finite CPU FP32 state")
    target = Predictor(replace(model.spec, family="simvp_native2"))
    channels = target.net.temporal_in.in_channels
    need((model.net.temporal_in.in_channels, channels) == (170, 34), "unexpected mixer layout")
    # Each real frame contributes 16 feature channels and a validity channel.
    # The padded mixer places both real frames in its final two slots.
    key = "net.temporal_in.weight"
    source[key] = source[key][:, -channels:].contiguous()
    target.load_state_dict(source, strict=True)
    return target.eval().requires_grad_(False)


def native_scale(spec: ModelSpec, expected_initial: str) -> Predictor:
    """Build a fresh trainable pair member with matched draws and native fan-in."""
    _padded_short(spec)
    fresh = Predictor(spec)
    need(state_hash(fresh) == expected_initial, "padded initialization digest")
    net = project_short(fresh)
    layer = net.net.temporal_in
    scale = sqrt(fresh.net.temporal_in.in_channels / layer.in_channels)
    # Uniform initialization scales with inverse sqrt(fan_in) for weight and bias.
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.mul_(scale)
    return net.requires_grad_(True).train()
