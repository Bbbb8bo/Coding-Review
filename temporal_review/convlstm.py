"""Single-layer ConvLSTM predictor for the C2 synthetic CPU stage.

The model is intentionally small and explicit. It receives only history pixels
and predicts ten future frames by recursively feeding its own predictions. It
never accepts a target, position, appearance, sample id, or group id.

Importing this module is safe without PyTorch. Constructing a model without
PyTorch raises ``ConvLSTMError`` with the dependency error attached.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - dependency branch is covered by the no-torch test
    import torch
    from torch import nn
    import torch.nn.functional as F

    _TORCH_IMPORT_ERROR: BaseException | None = None
except ImportError as error:  # pragma: no cover - exercised in the no-torch env
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = error


GATE_ORDER = ("input", "forget", "output", "cell_candidate")
HISTORY_LENGTHS = (2, 10)
HORIZON = 10
IMAGE_SIZE = 64
INPUT_CHANNELS = 1
HIDDEN_CHANNELS = 32
KERNEL_SIZE = 3
OUTPUT_CHANNELS = 1


class ConvLSTMError(RuntimeError):
    """Field-localized model/dependency error."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


def require_torch() -> None:
    """Raise a clear error if PyTorch is unavailable."""

    if torch is None or nn is None or F is None:
        detail = "PyTorch is required for C2 ConvLSTM training and inference."
        if _TORCH_IMPORT_ERROR is not None:
            detail = f"{detail} Import error: {_TORCH_IMPORT_ERROR}"
        raise ConvLSTMError("dependency", detail)


def _validate_history(history: Any) -> None:
    require_torch()
    if not isinstance(history, torch.Tensor):
        raise ConvLSTMError("history", "must be a torch.Tensor")
    if history.dtype != torch.float32:
        raise ConvLSTMError("history", "must be float32")
    if history.ndim != 5:
        raise ConvLSTMError("history", "must have shape [B,T,1,64,64]")
    batch, steps, channels, height, width = history.shape
    if batch < 1:
        raise ConvLSTMError("history", "batch dimension must be positive")
    if steps not in HISTORY_LENGTHS:
        raise ConvLSTMError("history", "T must be 2 or 10")
    if channels != INPUT_CHANNELS:
        raise ConvLSTMError("history", "expected one image channel")
    if height != IMAGE_SIZE or width != IMAGE_SIZE:
        raise ConvLSTMError("history", "expected 64x64 frames")
    if not bool(torch.isfinite(history).all()):
        raise ConvLSTMError("history", "pixels must be finite")
    if bool((history < 0).any()) or bool((history > 1).any()):
        raise ConvLSTMError("history", "pixels must be in [0,1]")


class _ConvLSTMCellFallback:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        require_torch()


class _ConvLSTMFallback:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        require_torch()

    def architecture(self) -> dict[str, Any]:
        require_torch()
        return {}


if torch is not None:

    class ConvLSTMCell(nn.Module):  # type: ignore[misc]
        """Convolutional LSTM cell with four gates.

        Gate channels are concatenated in this fixed order:
        ``input, forget, output, cell_candidate``. The convolution maps
        ``[x_t, h_(t-1)]`` to four hidden-channel gates. State is never cached
        in the module; the caller carries ``(h, c)`` for one sequence.
        """

        def __init__(
            self,
            input_channels: int = INPUT_CHANNELS,
            hidden_channels: int = HIDDEN_CHANNELS,
            kernel_size: int = KERNEL_SIZE,
        ) -> None:
            super().__init__()
            if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 != 1:
                raise ConvLSTMError("kernel_size", "must be a positive odd integer")
            if type(hidden_channels) is not int or hidden_channels < 1:
                raise ConvLSTMError("hidden_channels", "must be a positive integer")
            self.input_channels = input_channels
            self.hidden_channels = hidden_channels
            self.kernel_size = kernel_size
            self.padding = kernel_size // 2
            self.gate_order = GATE_ORDER
            self.conv = nn.Conv2d(
                input_channels + hidden_channels,
                4 * hidden_channels,
                kernel_size=kernel_size,
                padding=self.padding,
            )

        def init_state(
            self,
            batch: int,
            height: int,
            width: int,
            *,
            device: Any,
            dtype: Any,
        ) -> tuple[Any, Any]:
            h = torch.zeros(batch, self.hidden_channels, height, width, device=device, dtype=dtype)
            c = torch.zeros(batch, self.hidden_channels, height, width, device=device, dtype=dtype)
            return h, c

        def forward(self, input_frame: Any, state: tuple[Any, Any]) -> tuple[Any, Any]:
            if not isinstance(input_frame, torch.Tensor):
                raise ConvLSTMError("input_frame", "must be a torch.Tensor")
            if input_frame.ndim != 4:
                raise ConvLSTMError("input_frame", "must have shape [B,1,H,W]")
            if input_frame.dtype != torch.float32:
                raise ConvLSTMError("input_frame", "must be float32")
            h_prev, c_prev = state
            combined = torch.cat((input_frame, h_prev), dim=1)
            gates = self.conv(combined)
            input_gate, forget_gate, output_gate, cell_candidate = torch.chunk(gates, 4, dim=1)
            input_gate = torch.sigmoid(input_gate)
            forget_gate = torch.sigmoid(forget_gate)
            output_gate = torch.sigmoid(output_gate)
            cell_candidate = torch.tanh(cell_candidate)
            c = forget_gate * c_prev + input_gate * cell_candidate
            h = output_gate * torch.tanh(c)
            return h, c

    class ConvLSTM(nn.Module):  # type: ignore[misc]
        """Single-layer ConvLSTM encoder plus ten-step recursive decoder."""

        def __init__(
            self,
            input_channels: int = INPUT_CHANNELS,
            hidden_channels: int = HIDDEN_CHANNELS,
            kernel_size: int = KERNEL_SIZE,
            output_channels: int = OUTPUT_CHANNELS,
            horizon: int = HORIZON,
        ) -> None:
            super().__init__()
            if horizon != HORIZON:
                raise ConvLSTMError("horizon", "C2 fixes the prediction horizon at 10")
            if type(output_channels) is not int or output_channels < 1:
                raise ConvLSTMError("output_channels", "must be a positive integer")
            if type(input_channels) is not int or input_channels < 1:
                raise ConvLSTMError("input_channels", "must be a positive integer")
            self.input_channels = input_channels
            self.hidden_channels = hidden_channels
            self.kernel_size = kernel_size
            self.output_channels = output_channels
            self.horizon = horizon
            self.gate_order = GATE_ORDER
            self.cell = ConvLSTMCell(input_channels, hidden_channels, kernel_size)
            self.output_head = nn.Conv2d(hidden_channels, output_channels, kernel_size=1)

        def architecture(self) -> dict[str, Any]:
            return {
                "class": "ConvLSTM",
                "layers": 1,
                "input_channels": self.input_channels,
                "hidden_channels": self.hidden_channels,
                "kernel_size": self.kernel_size,
                "padding": self.kernel_size // 2,
                "output_channels": self.output_channels,
                "output_head": "Conv2d(hidden_channels, 1, kernel=1) + sigmoid",
                "gate_order": list(self.gate_order),
                "initial_state": "zeros, newly allocated for every forward call",
                "decoder_first": "sigmoid(output_head(final encoder hidden state))",
                "decoder_recurrence": (
                    "feed the previously predicted frame into the same cell; "
                    "carry (h,c); never feed a target"
                ),
                "logits_interface": (
                    "forward_with_logits returns raw output-head logits and the "
                    "sigmoid frames from one shared recursion"
                ),
                "decoder_feedback": (
                    "the next cell receives sigmoid(current logits); the graph is "
                    "retained across all predicted steps"
                ),
                "history_lengths": list(HISTORY_LENGTHS),
                "horizon": self.horizon,
                "preserves_spatial_size": True,
                "uses_target_during_forward": False,
                "teacher_forcing": False,
                "augmentation": False,
                "random_inference": False,
            }

        def parameter_count(self) -> int:
            return sum(parameter.numel() for parameter in self.parameters())

        def forward_with_logits(self, history: Any, *, horizon: int | None = None) -> tuple[Any, Any]:
            """Return raw logits and sigmoid frames from one recursive pass.

            The first logits come from the output head applied to the final
            encoder hidden state.  Every later step feeds the previous
            ``sigmoid(logits)`` frame back into the same cell.  The sigmoid is
            applied exactly once per step and no target is used.
            """

            _validate_history(history)
            requested_horizon = self.horizon if horizon is None else horizon
            if requested_horizon != HORIZON:
                raise ConvLSTMError("horizon", "C2 fixes the prediction horizon at 10")
            batch, steps, _, height, width = history.shape
            device = history.device
            dtype = history.dtype
            h, c = self.cell.init_state(batch, height, width, device=device, dtype=dtype)
            for step in range(steps):
                h, c = self.cell(history[:, step], (h, c))
            logits = self.output_head(h)
            prediction = torch.sigmoid(logits)
            logits_outputs = [logits]
            outputs = [prediction]
            for _ in range(1, requested_horizon):
                h, c = self.cell(prediction, (h, c))
                logits = self.output_head(h)
                prediction = torch.sigmoid(logits)
                logits_outputs.append(logits)
                outputs.append(prediction)
            logits_output = torch.stack(logits_outputs, dim=1)
            output = torch.stack(outputs, dim=1)
            expected = (batch, HORIZON, self.output_channels, IMAGE_SIZE, IMAGE_SIZE)
            if logits_output.shape != expected or output.shape != expected:
                raise ConvLSTMError("output", "internal ConvLSTM output shape mismatch")
            return logits_output, output

        def forward(self, history: Any, *, horizon: int | None = None) -> Any:
            """Original interface: return only the ten sigmoid prediction frames."""

            _, output = self.forward_with_logits(history, horizon=horizon)
            return output

else:  # pragma: no cover - exercised in the no-torch env
    ConvLSTMCell = _ConvLSTMCellFallback  # type: ignore[assignment,misc]
    ConvLSTM = _ConvLSTMFallback  # type: ignore[assignment,misc]


__all__ = [
    "ConvLSTM",
    "ConvLSTMError",
    "ConvLSTMCell",
    "GATE_ORDER",
    "HIDDEN_CHANNELS",
    "HISTORY_LENGTHS",
    "HORIZON",
    "INPUT_CHANNELS",
    "KERNEL_SIZE",
    "OUTPUT_CHANNELS",
    "require_torch",
]
