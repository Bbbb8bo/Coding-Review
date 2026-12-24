"""Window-bound public video predictors. No data access, implicit device changes or teacher forcing."""
from __future__ import annotations
import copy
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
from torch import nn
from . import simvp_lite as sim
from .convlstm import ConvLSTM


def need(value, field):
    if not value:
        raise ValueError(field)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous()
        h.update(canonical([key, str(a.dtype),list(a.shape)]).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    family: str
    window: int
    seed: int
    dataset: str
    manifest_sha256: str
    config_sha256: str
    train_mean: float | None = None

    def __post_init__(self):
        need(self.family in ("convlstm", "simvp_lite_v1", "simvp_native2"), "family")
        need(type(self.window) is int and self.window in (2, 10), "window")
        need(self.family != "simvp_native2" or self.window == 2, "native T2")
        need(type(self.seed) is int and 0 <= self.seed < 2**63, "seed")
        need(self.dataset in ("fixture", "MovingMNIST", "KTH", "UCF101"), "dataset")
        for k in (self.manifest_sha256, self.config_sha256):
            need(isinstance(k,str) and re.fullmatch("[a-f0-9]{64}", k), "fingerprint")
        if self.train_mean is not None:
            need(type(self.train_mean) is float and 0 < self.train_mean < 1, "train_mean")


class NativeTwo(nn.Module):
    """Remove 136 always-empty columns, retaining both real-frame validity channels."""
    def __init__(self, parent):
        super().__init__()
        self.encoder = parent.encoder
        self.temporal_in = nn.Conv2d(34, 48, 1)
        with torch.no_grad():
            self.temporal_in.weight.copy_(parent.temporal_in.weight[:, -34:])
            self.temporal_in.bias.copy_(parent.temporal_in.bias)
        self.temporal_activation = parent.temporal_activation
        self.temporal_blocks = parent.temporal_blocks
        self.temporal_out = parent.temporal_out
        self.decoder = parent.decoder
        self.output_head = parent.output_head

    def forward_with_logits(self, history):
        b, t, _ = sim.SimVPLite._validate_history(history)
        need(t == 2, "native T2")
        z = self.encoder(history.reshape(2*b,1,64,64)).reshape(b,2,16,16,16)
        z = torch.cat((z,z.new_ones((b,2,1,16,16))), 2).reshape(b,34,16,16)
        z = self.temporal_activation(self.temporal_in(z))
        for block in self.temporal_blocks:
            z = block(z)
        z = self.temporal_out(z).reshape(10*b,16,16,16)
        logits = self.output_head(self.decoder(z)).reshape(b,10,1,64,64)
        return logits, torch.sigmoid(logits)


def make_backbone(spec):
    # The two windows always start from fresh CPU objects. Preserve caller RNG.
    saved = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(spec.seed)
            torch.random.default_generator.manual_seed(spec.seed)
            if spec.family == "convlstm":
                model = ConvLSTM()
            else:
                model = sim.SimVPLite()
                if spec.family == "simvp_native2":
                    model = NativeTwo(model)
            if spec.train_mean is not None:
                with torch.no_grad():
                    mu = spec.train_mean
                    model.output_head.bias.fill_(math.log(mu / (1-mu)))
            return model
    finally:
        random.setstate(saved)


class Predictor(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        need(type(spec) is ModelSpec, "spec")
        self.spec = spec
        self.net = make_backbone(spec)

    def forward_with_logits(self, history):
        need(isinstance(history,torch.Tensor) and history.ndim==5 and history.shape[1]==self.spec.window, "window")
        logits, pred = self.net.forward_with_logits(history)
        need(logits.shape == pred.shape == (len(history),10,1,64,64), "prediction shape")
        need(logits.dtype == pred.dtype == torch.float32, "FP32")
        need(torch.isfinite(logits).all() and torch.isfinite(pred).all(), "nonfinite output")
        return logits,pred

    def forward(self, history):
        return self.forward_with_logits(history)[1]

    def capacity(self):
        total = sum(p.numel() for p in self.parameters())
        unused = 6528 if self.spec.family=="simvp_lite_v1" and self.spec.window==2 else 0
        return dict(total=total, always_zero_input_weights=unused, reachable_upper_bound=total-unused)


def objective(logits, targets):
    need(isinstance(logits,torch.Tensor) and isinstance(targets,torch.Tensor), "tensors")
    need(logits.shape==targets.shape and targets.ndim==5 and tuple(targets.shape[1:])==(10,1,64,64) and len(targets)>0, "target")
    need(logits.dtype==targets.dtype==torch.float32 and logits.device==targets.device, "target type")
    need(torch.isfinite(logits).all() and torch.isfinite(targets).all() and targets.min()>=0 and targets.max()<=1, "bad values")
    return nn.functional.binary_cross_entropy_with_logits(logits,targets)


def optimizer_for(model):
    # Integration fixture settings only. Public run configuration still requires a separate freeze.
    return torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)


def check_optim(model,opt,step):
    need(type(opt) is torch.optim.AdamW and len(opt.param_groups)==1, "optimizer")
    group=opt.param_groups[0]
    need([id(p) for p in group['params']]==[id(p) for p in model.parameters()], "optimizer binding")
    need(type(step) is int and step>=0, "step")
    need(all(torch.isfinite(p).all() for p in model.parameters()), "weights")
    need(len(opt.state)==(len(group['params']) if step else 0), "optimizer count")
    if step:
        for p in model.parameters():
            st=opt.state.get(p,{})
            need(set(st)=={'step','exp_avg','exp_avg_sq'} and st['step'].item()==step, "optimizer step")
            for k in ('exp_avg','exp_avg_sq'):
                need(st[k].shape==p.shape and torch.isfinite(st[k]).all(), "optimizer moment")


def save_fixture(path,model,opt,step):
    """Exclusive CPU fixture checkpoint. Not a public training-resume authorization."""
    need(model.spec.dataset=="fixture" and all(p.device.type=="cpu" for p in model.parameters()), "fixture")
    check_optim(model,opt,step)
    with Path(path).open('xb') as f:
        torch.save(dict(spec=asdict(model.spec),step=step,weights=model.state_dict(),optimizer=opt.state_dict(),model_sha256=state_hash(model)),f)
    return digest(path)


def restore_fixture(path,expected_sha,spec,step):
    need(spec.dataset=="fixture" and digest(path)==expected_sha,"fixture digest")
    data=torch.load(path,map_location='cpu',weights_only=True)
    need(canonical(data['spec'])==canonical(asdict(spec)) and type(data['step']) is int and data['step']==step, "identity")
    model=Predictor(spec)
    model.load_state_dict(data['weights'],strict=True)
    need(state_hash(model)==data['model_sha256'],"state")
    opt=optimizer_for(model)
    reference=copy.deepcopy(opt.state_dict()['param_groups'])
    need(reference==data['optimizer']['param_groups'], "optimizer configuration")
    opt.load_state_dict(data['optimizer'])
    check_optim(model,opt,step)
    return model,opt
