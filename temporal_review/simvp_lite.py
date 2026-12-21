"""Small CPU SimVP-style variant for C4d-B-v1.

The class implements only the frozen ``simvp_lite_v1`` architecture described in
the dispatch card: per-frame spatial encoding, a dense cross-slot temporal
transform with five dilated residual spatial blocks, and a shared parallel
decoder/head.  It contains no training loop, data access, masking input, or
autoregressive branch.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
from torch import nn

from .trainer import seed_training

ARCHITECTURE_ID = "simvp_lite_v1"
HORIZON = 10
INPUT_SIZE = 64
INPUT_CHANNELS = 1
TRAIN_LOSS_DEFAULT = "bce_logits"
HISTORY_LENGTHS = (2, 10)
ENCODER_CHANNELS = (1, 8, 16)
ENCODER_KERNEL = 4
ENCODER_STRIDE = 2
ENCODER_PADDING = 1
TEMPORAL_IN_CHANNELS = 170
TEMPORAL_IN_OUT_CHANNELS = 48
TEMPORAL_DILATIONS = (1, 2, 4, 4, 4)
FUTURE_BLOCK_CHANNELS = 16
DECODER_CHANNELS = (16, 8, 32)
DECODER_KERNEL = 3
OUTPUT_CHANNELS = 1
T2_ZERO_COLUMNS = 8 * 17
PARAMETER_COUNT = 125_697
T2_POSSIBLE_PARAMETER_COUNT = 119_169
MAC_T2 = 139_386_880
MAC_T10 = 144_629_760


class SimVPLiteError(ValueError):
    """A localized SimVPLite input or argument error."""


INITIALIZATION_ALGORITHM = "cpu_uniform_fp32_v1"


# For each of the 12 nn.Conv2d modules: module name, the standard weight shape,
# and weight fan_in (shape[1] * shape[2] * shape[3]); a bias follows the same
# conv's fan_in.  fan_in is computed from these standard shapes, never from a
# possibly tampered live tensor.
_CPU_INIT_CONVS = (
    ("encoder.0", (8, 1, 4, 4), 1 * 4 * 4),
    ("encoder.2", (16, 8, 4, 4), 8 * 4 * 4),
    ("temporal_in", (TEMPORAL_IN_OUT_CHANNELS, TEMPORAL_IN_CHANNELS, 1, 1), TEMPORAL_IN_CHANNELS),
    *(
        (f"temporal_blocks.{i}.conv", (48, 48, 3, 3), 48 * 3 * 3)
        for i in range(len(TEMPORAL_DILATIONS))
    ),
    ("temporal_out", (HORIZON * FUTURE_BLOCK_CHANNELS, TEMPORAL_IN_OUT_CHANNELS, 1, 1), TEMPORAL_IN_OUT_CHANNELS),
    ("decoder.1", (DECODER_CHANNELS[1], DECODER_CHANNELS[0], 3, 3), DECODER_CHANNELS[0] * 3 * 3),
    ("decoder.4", (DECODER_CHANNELS[2], DECODER_CHANNELS[1], 3, 3), DECODER_CHANNELS[1] * 3 * 3),
    ("output_head", (OUTPUT_CHANNELS, DECODER_CHANNELS[2], 1, 1), DECODER_CHANNELS[2]),
)
# named_parameters() order: each bias immediately follows its weight.
_CPU_INIT_PARAMETERS = tuple(
    item
    for name, shape, fan_in in _CPU_INIT_CONVS
    for item in ((f"{name}.weight", shape, fan_in), (f"{name}.bias", (shape[0],), fan_in))
)


def _cpu_init_fail(message: str) -> SimVPLiteError:
    return SimVPLiteError(f"{INITIALIZATION_ALGORITHM}: {message}")


def _state_digest(state_dict: dict[str, torch.Tensor]) -> str:
    """sha256 over sorted state_dict entries; mirrors c4b_calibration.state_digest."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes(order="C"))
    return digest.hexdigest()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(torch.int32)


def _replay_init(before_rng: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Replay the default Conv2d CPU stream with an independent generator.

    Returns (separate_candidates, single_round_candidates, final_generator_state).
    The global default generator is never touched or reseeded.
    """

    generator = torch.Generator(device="cpu")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise _cpu_init_fail(f"private generator is on {generator.device}, expected cpu")
    try:
        generator.set_state(before_rng)
    except (RuntimeError, ValueError) as exc:
        raise _cpu_init_fail("unusable CPU generator state") from exc
    separate: list[torch.Tensor] = []
    single: list[torch.Tensor] = []
    for _name, shape, fan_in in _CPU_INIT_PARAMETERS:
        u = torch.rand(shape, dtype=torch.float32, device="cpu", generator=generator)
        bound = torch.tensor(1.0 / math.sqrt(fan_in), dtype=torch.float32, device="cpu")
        x = torch.mul(u, bound * 2.0)  # FP32 product kept as its own tensor
        separate.append(torch.sub(x, bound))
        single.append((u.to(torch.float64) * (2.0 * float(bound)) - float(bound)).to(torch.float32))
    return separate, single, generator.get_state()


def _canonicalize_cpu_initialization(model: nn.Module, before_rng: torch.Tensor) -> dict[str, Any]:
    """Verify and, only if needed, canonicalize the 24 default-init tensors.

    Everything is validated before any write: a failure raises SimVPLiteError and
    leaves the model and the global RNG untouched.  A native separate-FP32 model
    is not written (no ``_version`` change); a uniformly single-round model is
    overwritten in place (``copy_`` on the original Parameter, under
    ``torch.no_grad()`), then both the state and RNG are re-checked bitwise.
    """

    if not isinstance(before_rng, torch.Tensor) or before_rng.device.type != "cpu" or before_rng.dtype != torch.uint8:
        raise _cpu_init_fail("before_rng must be a CPU torch.uint8 RNG-state tensor")
    if before_rng.shape != torch.get_rng_state().shape or not before_rng.is_contiguous():
        raise _cpu_init_fail(f"before_rng has unusable shape {tuple(before_rng.shape)}")
    if not isinstance(model, nn.Module):
        raise _cpu_init_fail("model must be an nn.Module")

    named = list(model.named_parameters())
    expected_names = [entry[0] for entry in _CPU_INIT_PARAMETERS]
    actual_names = [name for name, _ in named]
    if len(named) != len(expected_names):
        first_missing = next((n for n in expected_names if n not in actual_names), None)
        raise _cpu_init_fail(
            f"expected {len(expected_names)} parameters, found {len(named)} (first missing {first_missing!r})"
        )
    for index, (name, _param) in enumerate(named):
        expected_name = expected_names[index]
        if name != expected_name:
            raise _cpu_init_fail(
                f"named_parameters order/name mismatch at index {index}: got {name!r}, expected {expected_name!r}"
            )
    for (name, param), (_, shape, _fan_in) in zip(named, _CPU_INIT_PARAMETERS):
        if not isinstance(param, torch.nn.Parameter):
            raise _cpu_init_fail(f"{name}: not a Parameter")
        if param.device.type != "cpu":
            raise _cpu_init_fail(f"{name}: device {param.device} is not cpu")
        if param.dtype != torch.float32:
            raise _cpu_init_fail(f"{name}: dtype {param.dtype} is not torch.float32")
        if not bool(torch.isfinite(param).all()):
            raise _cpu_init_fail(f"{name}: contains non-finite values")
        if tuple(param.shape) != shape:
            raise _cpu_init_fail(f"{name}: shape {tuple(param.shape)} != {shape}")

    before_state = torch.get_rng_state()
    if before_state.device.type != "cpu" or before_state.dtype != torch.uint8:
        raise _cpu_init_fail("global RNG state is not a CPU uint8 tensor")
    originals = [param.detach().clone() for _, param in named]
    separate, single, replay_final_state = _replay_init(before_rng)
    after_state = torch.get_rng_state()
    if not torch.equal(replay_final_state, after_state):
        raise _cpu_init_fail("private generator final state differs from global torch.get_rng_state()")

    # Collect all original tensors and both candidate sets first, as a whole.
    modes: list[str | None] = []
    for index, (name, _param) in enumerate(named):
        current = _bits(originals[index])
        is_sep = bool(torch.equal(current, _bits(separate[index])))
        is_sin = bool(torch.equal(current, _bits(single[index])))
        if is_sep and is_sin:
            modes.append(None)
        elif is_sep:
            modes.append("separate")
        elif is_sin:
            modes.append("single_round")
        else:
            raise _cpu_init_fail(f"{name}: bits match neither separate-FP32 nor single-round initialization")

    distinct = {mode for mode in modes if mode is not None}
    if len(distinct) > 1:
        # Reject per-layer mixing outright: no tolerance, no best-effort repair.
        first_round = next(name for (name, _), mode in zip(named, modes) if mode == "single_round")
        first_sep = next(name for (name, _), mode in zip(named, modes) if mode == "separate")
        raise _cpu_init_fail(
            f"mixed initialization forms rejected: {first_sep} is separate-FP32, {first_round} is single-round"
        )
    if distinct:
        native_mode = distinct.pop()
    else:
        # Every tensor is bit-identical in both forms: the stored value is already canonical.
        native_mode = "separate"

    before_state_dict = {name: originals[i] for i, (name, _) in enumerate(named)}
    before_sha = _state_digest(before_state_dict)
    max_abs_diff = 0.0
    changed_count = 0
    for index in range(len(named)):
        diff = (originals[index].to(torch.float64) - separate[index].to(torch.float64)).abs().max()
        max_abs_diff = max(max_abs_diff, float(diff))
        changed_count += int((_bits(originals[index]) != _bits(separate[index])).sum())

    if native_mode == "single_round":
        with torch.no_grad():
            for (_name, param), canonical in zip(named, separate):
                param.copy_(canonical)
    for index, (name, param) in enumerate(named):
        if not torch.equal(_bits(param), _bits(separate[index])):
            raise _cpu_init_fail(f"{name}: final value differs from canonical form")
    if not torch.equal(torch.get_rng_state(), before_state):
        raise _cpu_init_fail("global RNG state changed during canonicalization")
    after_state_dict = {name: param.detach() for name, param in named}
    after_sha = _state_digest(after_state_dict)
    written = native_mode == "single_round"
    return {
        "algorithm": INITIALIZATION_ALGORITHM,
        "native_mode": native_mode,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "changed_count": int(changed_count) if written else 0,
        "max_abs_diff": float(max_abs_diff) if written else 0.0,
        "rng_aligned": True,
    }


def _architecture() -> dict[str, Any]:
    return {
        "id": ARCHITECTURE_ID,
        "class": "SimVPLite",
        "input": {
            "dtype": "float32",
            "shape": ["B", "T", 1, 64, 64],
            "batch": "B > 0",
            "time_lengths": list(HISTORY_LENGTHS),
            "range": [0.0, 1.0],
            "finite": True,
        },
        "output": {
            "dtype": "float32",
            "shape": ["B", HORIZON, 1, 64, 64],
            "steps": "future +1..+10",
            "activation": "sigmoid",
        },
        "encoder": {
            "frames_batched": "B*T actual frames only",
            "layers": [
                {"in": 1, "out": 8, "kernel": 4, "stride": 2, "padding": 1, "activation": "LeakyReLU(0.1)"},
                {"in": 8, "out": 16, "kernel": 4, "stride": 2, "padding": 1, "activation": "LeakyReLU(0.1)"},
            ],
            "feature_shape": ["B*T", 16, 16, 16],
            "normalization": None,
            "cross_frame": False,
        },
        "temporal": {
            "slots": 10,
            "slot_meaning": "-9..0",
            "slot_channels": 17,
            "feature_channels": 16,
            "validity_plane": "last channel of each slot; 1 for a real frame, 0 for missing",
            "validity": {"T2": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], "T10": [1] * 10},
            "alignment": "actual frames right-aligned; T2 slots 0..7 are zero after encoding",
            "input_channels": TEMPORAL_IN_CHANNELS,
            "input_conv": {"in": 170, "out": 48, "kernel": 1, "activation": "LeakyReLU(0.1)"},
            "residual_blocks": [
                {"index": index + 1, "in": 48, "out": 48, "kernel": 3, "stride": 1, "padding": dilation, "dilation": dilation, "branch": "LeakyReLU(Conv2d(x),0.1)", "skip": "x + branch"}
                for index, dilation in enumerate(TEMPORAL_DILATIONS)
            ],
            "output_conv": {"in": 48, "out": 160, "kernel": 1, "activation": None},
            "future_blocks": HORIZON,
            "future_block_channels": FUTURE_BLOCK_CHANNELS,
            "dense_cross_slot": True,
        },
        "decoder": {
            "batch": "B*10",
            "layers": [
                {"kind": "nearest_upsample", "scale": 2},
                {"kind": "conv", "in": 16, "out": 8, "kernel": 3, "stride": 1, "padding": 1, "activation": "LeakyReLU(0.1)"},
                {"kind": "nearest_upsample", "scale": 2},
                {"kind": "conv", "in": 8, "out": 32, "kernel": 3, "stride": 1, "padding": 1, "activation": "LeakyReLU(0.1)"},
            ],
        },
        "output_head": {"kind": "Conv2d", "in": 32, "out": 1, "kernel": 1, "shared_over_time": True},
        "parameter_count": PARAMETER_COUNT,
        "t2_structurally_zero_columns": T2_ZERO_COLUMNS,
        "t2_zero_weights": T2_ZERO_COLUMNS * 48,
        "t2_possible_parameter_count": T2_POSSIBLE_PARAMETER_COUNT,
        "t10_possible_parameter_count": PARAMETER_COUNT,
        "mac": {"single_sample_dense_conv": {"T2": MAC_T2, "T10": MAC_T10}},
        "initialization": "PyTorch default after temporal_review.trainer.seed_training(seed)",
    }


class _TemporalResidual(nn.Module):
    def __init__(self, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=True)
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.activation(self.conv(x))


class SimVPLite(nn.Module):
    """Fixed lightweight SimVP-style two/ten-frame predictor."""

    def __init__(self) -> None:
        super().__init__()
        before_rng = torch.get_rng_state()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.1),
            nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.1),
        )
        self.temporal_in = nn.Conv2d(TEMPORAL_IN_CHANNELS, TEMPORAL_IN_OUT_CHANNELS, kernel_size=1, bias=True)
        self.temporal_activation = nn.LeakyReLU(0.1)
        self.temporal_blocks = nn.ModuleList([_TemporalResidual(dilation) for dilation in TEMPORAL_DILATIONS])
        self.temporal_out = nn.Conv2d(TEMPORAL_IN_OUT_CHANNELS, HORIZON * FUTURE_BLOCK_CHANNELS, kernel_size=1, bias=True)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.1),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(8, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.1),
        )
        self.output_head = nn.Conv2d(32, 1, kernel_size=1, bias=True)
        # Ordinary attribute (not a parameter/buffer): stays out of state_dict/architecture.
        self.initialization_audit = _canonicalize_cpu_initialization(self, before_rng)

    def architecture(self) -> dict[str, Any]:
        return _architecture()

    @staticmethod
    def _validate_history(history: Any) -> tuple[int, int, torch.Tensor]:
        if not isinstance(history, torch.Tensor):
            raise SimVPLiteError("history must be a torch.Tensor")
        if history.dtype != torch.float32:
            raise SimVPLiteError(f"history dtype must be torch.float32, got {history.dtype}")
        if history.ndim != 5:
            raise SimVPLiteError(f"history must have 5 dimensions [B,T,1,64,64], got shape {tuple(history.shape)}")
        batch, length, channels, height, width = history.shape
        if type(batch) is not int or batch <= 0:
            raise SimVPLiteError(f"batch size must be positive, got {batch}")
        if length not in HISTORY_LENGTHS:
            raise SimVPLiteError(f"history length must be 2 or 10, got {length}")
        if channels != INPUT_CHANNELS or height != INPUT_SIZE or width != INPUT_SIZE:
            raise SimVPLiteError(
                f"history must have one channel and size 64x64, got [{batch},{length},{channels},{height},{width}]"
            )
        if not bool(torch.isfinite(history).all()):
            raise SimVPLiteError("history must be finite")
        minimum = float(history.min())
        maximum = float(history.max())
        if minimum < 0.0 or maximum > 1.0:
            raise SimVPLiteError(f"history values must be in [0,1], got [{minimum}, {maximum}]")
        return int(batch), int(length), history

    @staticmethod
    def _validate_horizon(horizon: Any) -> None:
        if horizon is None:
            return
        if type(horizon) is not int or horizon != HORIZON:
            raise SimVPLiteError(f"horizon must be None or integer 10, got {horizon!r}")

    def _logits(self, history: torch.Tensor) -> torch.Tensor:
        batch, length, _ = history.shape[0], history.shape[1], history.shape[2]
        features = self.encoder(history.reshape(batch * length, 1, INPUT_SIZE, INPUT_SIZE))
        features = features.reshape(batch, length, 16, 16, 16)
        if length == HORIZON:
            valid = torch.ones((batch, HORIZON, 1, 16, 16), dtype=features.dtype, device=features.device)
            slots = torch.cat([features, valid], dim=2)
        else:
            valid_real = torch.ones((batch, length, 1, 16, 16), dtype=features.dtype, device=features.device)
            real = torch.cat([features, valid_real], dim=2)
            missing = features.new_zeros((batch, HORIZON - length, 17, 16, 16))
            slots = torch.cat([missing, real], dim=1)
        temporal_input = slots.reshape(batch, HORIZON * 17, 16, 16)
        x = self.temporal_activation(self.temporal_in(temporal_input))
        for block in self.temporal_blocks:
            x = block(x)
        x = self.temporal_out(x)
        future = x.reshape(batch, HORIZON, FUTURE_BLOCK_CHANNELS, 16, 16)
        decoded = self.decoder(future.reshape(batch * HORIZON, FUTURE_BLOCK_CHANNELS, 16, 16))
        logits = self.output_head(decoded)
        return logits.reshape(batch, HORIZON, OUTPUT_CHANNELS, INPUT_SIZE, INPUT_SIZE)

    def forward_with_logits(self, history: torch.Tensor, *, horizon: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_horizon(horizon)
        self._validate_history(history)
        logits = self._logits(history)
        return logits, torch.sigmoid(logits)

    def forward(self, history: torch.Tensor, *, horizon: int | None = None) -> torch.Tensor:
        self._validate_horizon(horizon)
        self._validate_history(history)
        return torch.sigmoid(self._logits(history))


def make_model(*, seed: int = 2024) -> SimVPLite:
    """Seed through the mother trainer and construct a fresh model."""

    seed_training(seed)
    return SimVPLite()


__all__ = [
    "ARCHITECTURE_ID",
    "HISTORY_LENGTHS",
    "HORIZON",
    "MAC_T10",
    "MAC_T2",
    "PARAMETER_COUNT",
    "T2_POSSIBLE_PARAMETER_COUNT",
    "T2_ZERO_COLUMNS",
    "SimVPLite",
    "SimVPLiteError",
    "make_model",
]
