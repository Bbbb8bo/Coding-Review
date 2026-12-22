"""Pair fits by frozen initialization and order. Select without held-out data."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import struct

import numpy as np
import torch

from .. import history_probe as probe
from ..policy_evaluation import Rule
from ..public_loader import BUNDLE, batches, block, file_hash, guard
from ..public_models import ModelSpec, Predictor, state_hash
from ..public_schedule import training_order
from ..public_training import aggregate, id_hash, train_case, write_json
from .data import DATASETS

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "public-v2"
PINS = {2024: "1fdc9bfe4618ef5d1c3bb1434d354ac508ad51f1cc865f4f6724b4fba2932673",
        2025: "97e9b6d255854fddb1f87b8e3bd546f004cc95dfa1f0f73e374a76ebd071b9ee",
        2026: "ab9cbf8a1f64eb4e1af55801ea364a0a575871ae7568384bc73d952994fe2b85"}
FAMILIES = ("convlstm", "simvp_lite_v1")
GRID = [(ds, family, w) for ds, family, windows in (
    ("MovingMNIST", "convlstm", (2, 10)), ("MovingMNIST", "simvp_lite_v1", (10, 2)),
    ("KTH", "convlstm", (10, 2)), ("KTH", "simvp_lite_v1", (2, 10))) for w in windows]


def configuration(seed):
    path = CONFIG / f"{seed}.json"
    guard(seed in PINS and file_hash(path) == PINS[seed], "training configuration")
    cfg = json.loads(path.read_bytes())
    guard(cfg["seed"] == seed and cfg["batch"] == 8 and cfg["steps"] == 3000 and
          cfg["candidates"] == list(range(0, 3001, 150)), "update budget")
    return cfg


def schedule(ds, cfg, train_rows, select_rows):
    meta = cfg["datasets"][ds]
    guard((len(train_rows), len(select_rows)) == (meta["n_train"], meta["n_select"]),
          "development counts")
    order = training_order(ds, cfg["seed"])
    guard(hashlib.sha256(struct.pack("<24000H", *order)).hexdigest() == meta["order"],
          "training schedule")
    guard(id_hash([train_rows[i]["sample_id"] for i in order]) == meta["train_ids"]
          and id_hash([r["sample_id"] for r in select_rows]) == meta["select_ids"], "order IDs")
    for k in ("unit", "sample_id"):
        guard({r[k] for r in train_rows}.isdisjoint(r[k] for r in select_rows), "leakage")
    return order


def specification(cfg, ds, family, w):
    return ModelSpec(family, w, cfg["seed"], ds, BUNDLE, cfg["config_sha256"],
                     cfg["datasets"][ds]["mean"])


def initial_state(spec, expected):
    """Reproduce the original CPU initialization even on two-rounding torch builds."""
    net = Predictor(spec)
    if state_hash(net) == expected:
        return None
    guard(spec.family == "convlstm", "unrecognized initial state")
    generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    values = {}
    for name, param in net.named_parameters():
        if name.endswith(".weight"):
            bound = float(torch.tensor(1 / math.sqrt(math.prod(param.shape[1:])),
                                       dtype=torch.float32))
        u = torch.rand(param.shape, generator=generator, dtype=torch.float32)
        values[name] = (u.double() * (2 * bound) - bound).float()
    mu = spec.train_mean
    values["net.output_head.bias"].fill_(math.log(mu / (1 - mu)))
    net.load_state_dict(values, strict=True)
    guard(state_hash(net) == expected, "cannot reconstruct original initialization")
    return values


def configure(device):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    guard(torch.get_default_dtype() == torch.float32 and not torch.is_autocast_enabled(), "FP32")
    if device.type == "cuda":
        guard(torch.cuda.is_available(), "CUDA unavailable")
    return dict(device=str(device), torch=str(torch.__version__), numpy=np.__version__,
                cuda=torch.version.cuda, threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)


def restore(folder, record, spec):
    path = folder / f"{record['step']:04d}.pt"
    guard(file_hash(path) == record["checkpoint_sha256"], "checkpoint digest")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    guard(obj["binding"]["spec"] == asdict(spec) and obj["step"] == record["step"]
          and obj["next_position"] == obj["step"] * 8, "checkpoint binding")
    net = Predictor(spec)
    net.load_state_dict(obj["model"], strict=True)
    guard(state_hash(net) == obj["model_sha256"] == record["model_sha256"], "state")
    return net.eval()


def select_best(ready):
    return min(ready, key=lambda r: (r["mse"], r["step"]))


@torch.inference_mode()
def probe_rule(select, nets, steps, threshold, out):
    """Independently measure the selection signal, using CPU float32 predictions."""
    long = nets[10]
    spec = long.spec
    guard(all(not m.training and m.spec.window == w and
              m.spec == ModelSpec(**{**asdict(spec), "window": w}) for w, m in nets.items()),
          "paired model binding")
    results, units = [], []
    for part, data in batches(*select, 8):
        guard(all(r["dataset"] == spec.dataset for r in part), "probe dataset")
        x = torch.from_numpy(data[:, :10].copy())
        goal = torch.from_numpy(data[:, 10:]).double()
        versions, _ = probe.variants(x, probe.plans(part))
        predictions = [nets[2](x[:, 8:].contiguous()), long(x)] + [long(v) for v in versions]
        predictions.append(x[:, -1:].expand_as(goal))
        results.append(np.stack([(p.double() - goal).square().mean((2, 3, 4)).numpy()
                                 for p in predictions], axis=1))
        units.extend(r["unit"] for r in part)
    mse = np.concatenate(results)
    with out.open("xb") as f:
        np.save(f, mse, allow_pickle=False)
    signal = aggregate(mse[:, 2:7].mean(1), units) - aggregate(mse[:, 1], units)
    return Rule(spec.dataset, spec.family, spec.seed, tuple(steps), float(threshold),
                signal, aggregate(mse[:, -1], units))


def fit(bundle, out, seed, device):
    cfg = configuration(seed)
    environment = configure(device)
    blocks, thresholds = {}, {}
    for ds in DATASETS:
        train, select = (block(bundle, ds, role) for role in ("train", "select"))
        order = schedule(ds, cfg, train[0], select[0])
        total = math.fsum(float(x.sum(dtype=np.float64)) for _, x in batches(*train, 8))
        guard(abs(total / train[1].size - cfg["datasets"][ds]["mean"]) < 1e-12, "train mean")
        thresholds[ds] = np.median(np.concatenate([probe.last_motion(x)
                                                  for _, x in batches(*train, 8)]))
        blocks[ds] = train, select, order
    states = {(ds, family, w): initial_state(specification(cfg, ds, family, w),
                                              cfg["server_init"][ds + "/" + family])
              for ds, family, w in GRID}
    environment["reconstructed"] = ["-".join(map(str, k)) for k, v in states.items()
                                    if v is not None]
    out.mkdir(parents=True)
    write_json(out / "environment.json", environment)
    selected = {}
    for ds, family, w in GRID:
        spec = specification(cfg, ds, family, w)
        name = f"{ds}-{family}-{w}"
        ready = train_case(spec, *blocks[ds], cfg["server_init"][ds + "/" + family],
                           out / name, device, initial_state=states[ds, family, w])
        guard([r["step"] for r in ready] == cfg["candidates"], "candidate schedule")
        best = select_best(ready)
        ref = cfg["reference"][f"{ds}/{family}/{w}"]
        selected[name] = dict(best, matches_reference=(
            best["step"] == ref["step"] and best["model_sha256"] == ref["state"]))
        print(name, "selected", best["step"], "reference state matched",
              selected[name]["matches_reference"], flush=True)
    rules = []
    for ds in DATASETS:
        for family in FAMILIES:
            nets, steps = {}, []
            for w in (2, 10):
                name = f"{ds}-{family}-{w}"
                rec = selected[name]
                nets[w] = restore(out / name, rec, specification(cfg, ds, family, w))
                steps.append(rec["step"])
            rule = probe_rule(blocks[ds][1], nets, steps, thresholds[ds],
                              out / f"probe-{ds}-{family}.npy")
            rules.append(rule.record())
    write_json(out / "selected.json", dict(seed=seed, config=PINS[seed], selected=selected, rules=rules))
