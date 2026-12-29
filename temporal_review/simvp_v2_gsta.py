"""Audited SimVPv2 gSTA adapter for the standard-forecaster replication.

The spatial encoder, gSTA block and decoder follow the official SimVPv2
implementation at https://github.com/chengtan9907/SimVPv2, commit
eecf8a3078f0a178dbc7b28723da20f94ce36985. This file keeps the dependency
surface local and adds an explicit temporal projection only when the requested
input history and ten-frame output horizon differ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


SOURCE_REPOSITORY = "https://github.com/chengtan9907/SimVPv2"
SOURCE_COMMIT = "eecf8a3078f0a178dbc7b28723da20f94ce36985"
ARCHITECTURE_ID = "simvp_v2_gsta_adapter_v1"
HORIZON = 10
INPUT_SIZE = 64
INPUT_CHANNELS = 1


@dataclass(frozen=True)
class SimVPConfig:
    dataset: str
    input_length: int
    output_length: int = HORIZON
    hid_t_override: int | None = None

    def __post_init__(self) -> None:
        if self.dataset not in {"KTH", "MovingMNIST", "UCF101"}:
            raise ValueError("dataset")
        if type(self.input_length) is not int or self.input_length not in {2, 10}:
            raise ValueError("input_length")
        if type(self.output_length) is not int or self.output_length != HORIZON:
            raise ValueError("output_length")
        if self.hid_t_override is not None and (type(self.hid_t_override) is not int or self.hid_t_override <= 0):
            raise ValueError("hid_t_override")

    @property
    def model(self) -> dict[str, Any]:
        if self.dataset == "KTH":
            params = {
                "hid_S": 64,
                "hid_T": 256,
                "N_S": 2,
                "N_T": 6,
                "drop_path": 0.2,
                "spatio_kernel_enc": 3,
                "spatio_kernel_dec": 3,
            }
        elif self.dataset == "MovingMNIST":
            params = {
                "hid_S": 64,
                "hid_T": 512,
                "N_S": 4,
                "N_T": 8,
                "drop_path": 0.0,
                "spatio_kernel_enc": 3,
                "spatio_kernel_dec": 3,
            }
        else:
            # UCF101 uses the same 64x64 grayscale contract as KTH. The
            # natural-video adapter is registered explicitly and has its own
            # dataset identity in every run manifest.
            params = {
                "hid_S": 64,
                "hid_T": 256,
                "N_S": 2,
                "N_T": 6,
                "drop_path": 0.2,
                "spatio_kernel_enc": 3,
                "spatio_kernel_dec": 3,
            }
        if self.hid_t_override is not None:
            params["hid_T"] = self.hid_t_override
        return params


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError("drop_prob")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device) < keep
        return x * mask / keep


class BasicConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        *,
        upsampling: bool = False,
        act_norm: bool = False,
    ) -> None:
        super().__init__()
        if upsampling:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels * 4,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                ),
                nn.PixelShuffle(2),
            )
        else:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        self.act_norm = bool(act_norm)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU(inplace=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y


class ConvSC(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel_size: int = 3,
        *,
        downsampling: bool = False,
        upsampling: bool = False,
        act_norm: bool = True,
    ) -> None:
        super().__init__()
        stride = 2 if downsampling else 1
        padding = (kernel_size - stride + 1) // 2
        self.conv = BasicConv2d(
            c_in,
            c_out,
            kernel_size,
            stride=stride,
            padding=padding,
            upsampling=upsampling,
            act_norm=act_norm,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, c_in: int, c_hid: int, n_s: int, kernel: int) -> None:
        super().__init__()
        samplings = [False, True] * (n_s // 2)
        samplings = samplings[:n_s]
        self.enc = nn.Sequential(
            ConvSC(c_in, c_hid, kernel, downsampling=samplings[0]),
            *(
                ConvSC(c_hid, c_hid, kernel, downsampling=downsample)
                for downsample in samplings[1:]
            ),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc1 = self.enc[0](x)
        latent = enc1
        for layer in self.enc[1:]:
            latent = layer(latent)
        return latent, enc1


class Decoder(nn.Module):
    def __init__(self, c_hid: int, c_out: int, n_s: int, kernel: int) -> None:
        super().__init__()
        samplings = list(reversed(([False, True] * (n_s // 2))[:n_s]))
        self.dec = nn.Sequential(
            *(
                ConvSC(c_hid, c_hid, kernel, upsampling=upsample)
                for upsample in samplings
            )
        )
        self.readout = nn.Conv2d(c_hid, c_out, 1)

    def forward(self, hidden: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = hidden
        for layer in self.dec[:-1]:
            x = layer(x)
        x = self.dec[-1](x + skip)
        return self.readout(x)


class MixMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(
            hidden_features, hidden_features, 3, padding=1, groups=hidden_features
        )
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, in_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0.0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class AttentionModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 21, dilation: int = 3) -> None:
        super().__init__()
        d_k = 2 * dilation - 1
        d_p = (d_k - 1) // 2
        dd_k = kernel_size // dilation + ((kernel_size // dilation) % 2 - 1)
        dd_p = dilation * (dd_k - 1) // 2
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(
            dim, dim, dd_k, padding=dd_p, groups=dim, dilation=dilation
        )
        self.conv1 = nn.Conv2d(dim, 2 * dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        f_g = self.conv1(attn)
        f_x, g_x = torch.chunk(f_g, 2, dim=1)
        return torch.sigmoid(g_x) * f_x


class SpatialAttention(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 21) -> None:
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(dim, kernel_size)
        self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        return x + shortcut


class GASubBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = SpatialAttention(dim)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MixMlp(dim, int(dim * mlp_ratio), drop)
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(
            self.layer_scale_1[:, None, None] * self.attn(self.norm1(x))
        )
        x = x + self.drop_path(
            self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x))
        )
        return x


class MetaBlock(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        input_resolution: tuple[int, int],
        mlp_ratio: float,
        drop: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.block = GASubBlock(c_in, mlp_ratio, drop, drop_path)
        self.reduction = (
            nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduction(self.block(x))


class MidMetaNet(nn.Module):
    def __init__(
        self,
        channel_in: int,
        channel_hid: int,
        n_t: int,
        *,
        mlp_ratio: float,
        drop: float,
        drop_path: float,
        input_resolution: tuple[int, int],
    ) -> None:
        super().__init__()
        if n_t < 2:
            raise ValueError("n_t")
        rates = torch.linspace(1e-2, drop_path, n_t).tolist()
        layers = [
            MetaBlock(
                channel_in,
                channel_hid,
                input_resolution,
                mlp_ratio,
                drop,
                rates[0],
            )
        ]
        layers.extend(
            MetaBlock(
                channel_hid,
                channel_hid,
                input_resolution,
                mlp_ratio,
                drop,
                rates[i],
            )
            for i in range(1, n_t - 1)
        )
        layers.append(
            MetaBlock(
                channel_hid,
                channel_in,
                input_resolution,
                mlp_ratio,
                drop,
                rates[-1],
            )
        )
        self.enc = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.enc:
            x = layer(x)
        return x


class SimVPV2GSTA(nn.Module):
    def __init__(self, config: SimVPConfig) -> None:
        super().__init__()
        self.config = config
        params = config.model
        self.input_length = config.input_length
        self.output_length = config.output_length
        self.hid_s = int(params["hid_S"])
        self.hid_t = int(params["hid_T"])
        self.n_s = int(params["N_S"])
        self.n_t = int(params["N_T"])
        self.encoder = Encoder(
            INPUT_CHANNELS, self.hid_s, self.n_s, int(params["spatio_kernel_enc"])
        )
        self.decoder = Decoder(
            self.hid_s, INPUT_CHANNELS, self.n_s, int(params["spatio_kernel_dec"])
        )
        latent_size = INPUT_SIZE // (2 ** (self.n_s // 2))
        self.hidden = MidMetaNet(
            self.input_length * self.hid_s,
            self.hid_t,
            self.n_t,
            # SimVPv2's SimVP_Model default is mlp_ratio=8.0. The public
            # KTH and MovingMNIST configs do not override that default.
            mlp_ratio=8.0,
            drop=0.0,
            drop_path=float(params["drop_path"]),
            input_resolution=(latent_size, latent_size),
        )
        if self.output_length == self.input_length:
            self.temporal_projection: nn.Module = nn.Identity()
            self.skip_projection: nn.Module = nn.Identity()
        else:
            self.temporal_projection = nn.Conv2d(
                self.input_length * self.hid_s,
                self.output_length * self.hid_s,
                1,
            )
            self.skip_projection = nn.Conv2d(
                self.input_length * self.hid_s,
                self.output_length * self.hid_s,
                1,
            )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(history, torch.Tensor)
            or history.dtype != torch.float32
            or history.ndim != 5
            or history.shape[1] != self.input_length
            or tuple(history.shape[2:]) != (1, INPUT_SIZE, INPUT_SIZE)
            or not bool(torch.isfinite(history).all())
            or not bool(((history >= 0.0) & (history <= 1.0)).all())
        ):
            raise ValueError("history")
        b, t, c, h, w = history.shape
        encoded, skip = self.encoder(history.reshape(b * t, c, h, w))
        _, c_hid, h_latent, w_latent = encoded.shape
        latent = encoded.reshape(b, t * c_hid, h_latent, w_latent)
        latent = self.hidden(latent)
        latent = self.temporal_projection(latent)
        skip = skip.reshape(b, t * c_hid, skip.shape[-2], skip.shape[-1])
        skip = self.skip_projection(skip)
        latent = latent.reshape(b * self.output_length, c_hid, h_latent, w_latent)
        skip = skip.reshape(b * self.output_length, c_hid, skip.shape[-2], skip.shape[-1])
        out = self.decoder(latent, skip)
        out = out.reshape(b, self.output_length, 1, INPUT_SIZE, INPUT_SIZE)
        return out


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def architecture_manifest(config: SimVPConfig) -> dict[str, Any]:
    model = config.model
    return {
        "architecture_id": ARCHITECTURE_ID,
        "source_repository": SOURCE_REPOSITORY,
        "source_commit": SOURCE_COMMIT,
        "dataset": config.dataset,
        "input_length": config.input_length,
        "output_length": config.output_length,
        "model": model,
        "parameter_count": parameter_count(SimVPV2GSTA(config)),
        "adapter": "temporal_projection_and_skip_projection_when_input_length_differs",
    }

