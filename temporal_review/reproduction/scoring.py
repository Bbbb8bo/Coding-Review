"""Freeze history-only decisions before scoring. Produce a separate rerun archive."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .. import baselines, heldout_io as logs
from ..device_metrics import frame_errors
from ..history_only import audit_history
from ..history_probe import variants
from ..kth_profiles import ACTIONS, SUBJECTS
from ..perturbations import SampleIdentity, shuffle_plans_for_sample
from ..policy_evaluation import Rule, assign
from ..public_loader import block, file_hash, guard, pixel_hash
from ..public_training import aggregate, write_json
from .data import DATASETS, FRAME, TEST_SIZES, test_sequences
from .training import PINS, configuration, configure, restore, select_best, specification


def check_rule(rule, probe, units):
    guard(probe.shape == (len(units), 10, 10), "probe axes")
    signal = aggregate(probe[:, 2:7].mean(1), units) - aggregate(probe[:, 1], units)
    copy = aggregate(probe[:, -1], units)
    guard(abs(signal - rule.signal) <= 1e-12 and abs(copy - rule.copy) <= 1e-12,
          "selection signal")
    threshold = {"MovingMNIST": 0.02277688419644619, "KTH": 0.0050497855845605955}
    guard(abs(rule.threshold - threshold[rule.dataset]) <= 1e-12, "training median")


def load_pairs(fits, bundle):
    """Validate the complete grid and checkpoint choices before touching evaluation inputs."""
    rules, models, matches = [], {}, {}
    units = {ds: [r["unit"] for r in block(bundle, ds, "select")[0]] for ds in DATASETS}
    for seed, pin in PINS.items():
        root = fits / str(seed)
        cfg = configuration(seed)
        fit = json.loads((root / "selected.json").read_bytes())
        guard(fit["seed"] == seed and fit["config"] == pin, "seed binding")
        guard(len(fit["rules"]) == 4 and len(fit["selected"]) == 8, "whole matrix")
        for row in fit["rules"]:
            rule = Rule.from_record(row)
            ds, family = rule.dataset, rule.family
            guard(rule.seed == seed, "rule seed")
            probe = np.load(root / f"probe-{ds}-{family}.npy", allow_pickle=False)
            check_rule(rule, probe, units[ds])
            rules.append(rule.record())
            pair = {}
            for w, step in zip((2, 10), rule.steps, strict=True):
                name = f"{ds}-{family}-{w}"
                folder = root / name
                ready = [json.loads(l) for l in (folder / "ready.jsonl").read_bytes().splitlines()]
                guard([v["step"] for v in ready] == cfg["candidates"], "training grid")
                best = select_best(ready)
                sel = fit["selected"][name]
                guard(all(sel[k] == v for k, v in best.items()) and best["step"] == step,
                      "best checkpoint")
                pair[w] = restore(folder, best, specification(cfg, ds, family, w))
                ref = cfg["reference"][f"{ds}/{family}/{w}"]
                matches[f"{seed}-{name}"] = (step == ref["step"] and
                                             best["model_sha256"] == ref["state"])
            models[ds, family, seed] = pair
    logs.rule_index(rules)
    guard(len(matches) == 24, "model grid")
    return rules, models, matches


def spans(n):
    for start in range(0, n, 8):
        yield slice(start, min(n, start + 8))


def cache(records, n, folder, ds):
    """Separate streams on disk. The choice function never takes targets."""
    paths = [folder / f"{ds}-{name}.npy" for name in ("history", "future")]
    history, future = [np.lib.format.open_memmap(p, mode="w+", dtype="<f4",
                                               shape=(n, 10, *FRAME)) for p in paths]
    roster, goals = [], []
    for i, (r, x) in enumerate(records):
        guard(i < n and r["role"] == r["split"] == "test" and r["dataset"] == ds
              and pixel_hash(x) == r["source_sha256"] and pixel_hash(x[10:]) == r["target_sha256"],
              "input identity")
        history[i], future[i] = x[:10], x[10:]
        roster.append({k: r[k] for k in ("sample_id", "unit", "origin", "action",
                                          "protected_tail_sha256")})
        goals.append(r["target_sha256"])
    guard(len(roster) == n and len({r["sample_id"] for r in roster}) == n, "roster")
    history.flush()
    future.flush()
    return paths, roster, goals


def lock_history(ds, roster, history, rules):
    ids = [r["sample_id"] for r in roster]
    expected = [(r["sample_id"], r["protected_tail_sha256"]) for r in roster]
    chunks = ((ids[s], np.array(history[s], copy=True, order="C")) for s in spans(len(ids)))
    motion, hashes = audit_history(expected, chunks)
    actions, plans = {}, []
    for record in rules:
        if record["dataset"] != ds:
            continue
        rule = Rule.from_record(record)
        policy = assign(rule, ids, motion)
        actions[f"{rule.family}_{rule.seed}"] = dict(
            window=rule.window(), motion_long=list(policy.motion_long), digest=policy.digest())
    guard(actions and len({tuple(a["motion_long"]) for a in actions.values()}) == 1,
          "shared motion policy")
    for r in roster:
        key = SampleIdentity(ds, "test", "public-v2.0", r["unit"], r["sample_id"], r["origin"])
        five = [p.permutation for p in shuffle_plans_for_sample(key, base_seed=2024)]
        guard(len(set(five)) == len(five) == 5, "distinct permutations")
        plans.append(five)
    return dict(actions=actions, history_sha256=hashes, roster=roster,
                motion=motion.tolist(), permutations=plans)


@torch.inference_mode()
def evaluate(x, y, plans, models, device):
    """One batch. Each network gets only its own history and no targets."""
    xt = torch.from_numpy(x)
    adapted, changed = variants(xt, torch.as_tensor(plans, dtype=torch.long))
    inputs = [xt[:, 8:].contiguous(), xt] + adapted
    goal = torch.from_numpy(y)
    controls = [f(x[:, 8:].copy()) for f in
                (baselines.predict_last_frame_copy, baselines.predict_two_frame_horn_schunck)]
    output = {"controls": np.stack([frame_errors(torch.from_numpy(c), goal).numpy()
                                    for c in controls], axis=1)}
    tensors = [v.to(device) for v in inputs]
    target = goal.to(device)
    for key, nets in models.items():
        guard(set(nets) == {2, 10} and all(not m.training and m.spec.window == w
                                           for w, m in nets.items()), "evaluation mode")
        vals = []
        for j, item in enumerate(tensors):
            prediction = nets[2 if j == 0 else 10](item)
            vals.append(frame_errors(prediction, target).cpu().numpy())
        output[key] = np.stack(vals, axis=1)
    return output, changed


def export_block(folder, name, values):
    n, channels = values.shape[:2]
    guard(values.shape == (n, channels, 10, 3) and values.dtype == np.dtype("<f8")
          and np.isfinite(values).all(), "metric array")
    path = folder / name
    with gzip.open(path, "xt", encoding="ascii", newline="\n", compresslevel=5) as f:
        f.write(",".join(logs.VALUE_HEADER) + "\n")
        for i, row in enumerate(values):
            for j, a in enumerate(row):
                f.write(f"{i},{j}," + ",".join(map(repr, a.ravel().tolist())) + "\n")
    return dict(file=name, rows=n*channels, sha256=file_hash(path),
                binary64=hashlib.sha256(values.tobytes()).hexdigest())


def export_units(folder, ds, locked):
    name = ds + "-units.csv.gz"
    rows = locked["roster"]
    motion = next(iter(locked["actions"].values()))["motion_long"]
    with gzip.open(folder / name, "xt", encoding="ascii", newline="\n") as f:
        f.write("row,unit,action,motion_long\n")
        for i, (r, pick) in enumerate(zip(rows, motion, strict=True)):
            if ds == "MovingMNIST":
                guard(r["sample_id"] == r["unit"] == f"author-{i:05d}", "author order")
                unit, action = i, -1
            else:
                unit, action = SUBJECTS.index(r["unit"]), ACTIONS.index(r["action"])
            f.write(f"{i},{unit},{action},{int(pick)}\n")
    return dict(file=name, rows=len(rows), units=len({r["unit"] for r in rows}),
                sha256=file_hash(folder / name))


def score_set(ds, bundle, lock_path, digest, models, device, out):
    guard(file_hash(lock_path) == digest, "changed actions")
    locked = json.loads(lock_path.read_bytes())
    (p, q), roster, goals = bundle
    guard(roster == locked["roster"] and set(models) == set(locked["actions"]), "roster pairing")
    n = len(roster)
    result = {"units": export_units(out, ds, locked), "blocks": {}}
    x, y = [np.load(path, mmap_mode="r", allow_pickle=False) for path in (p, q)]
    parts = {k: [] for k in ["controls", *models]}
    changes = []
    for s in spans(n):
        hx, target = np.array(x[s], copy=True), np.array(y[s], copy=True)
        guard([pixel_hash(v) for v in hx] == locked["history_sha256"][s]
              and [pixel_hash(v) for v in target] == goals[s], "changed sequence")
        values, edits = evaluate(hx, target, locked["permutations"][s], models, device)
        for k, val in values.items():
            parts[k].append(val)
        changes.append(edits)
    for k, arrays in parts.items():
        result["blocks"][k] = export_block(out, f"{ds}-{k}.csv.gz", np.concatenate(arrays))
    write_json(out / f"{ds}-changes.json", np.concatenate(changes).tolist())
    return result


def score(root, bundle, fits, out, device):
    env = configure(device)
    rules, pairs, matches = load_pairs(fits, bundle)
    out.mkdir(parents=True)
    write_json(out / "rules.json", {"rules": rules})
    write_json(out / "fit-comparison.json", dict(matches_reference=matches, environment=env))
    index = dict(schema=1, channels=logs.CHANNELS, controls=logs.CONTROLS,
                 run="independent-rerun", sets={})
    with TemporaryDirectory(dir=out) as tmp:
        work, hashes = {}, {}
        for ds in DATASETS:
            work[ds] = cache(test_sequences(ds, root), TEST_SIZES[ds], Path(tmp), ds)
            paths, roster, _ = work[ds]
            x = np.load(paths[0], mmap_mode="r", allow_pickle=False)
            locked = lock_history(ds, roster, x, rules)
            del x
            guard(len(locked["actions"]) == 6, "decision coverage")
            path = out / f"{ds}-actions.json"
            write_json(path, locked)
            hashes[ds] = file_hash(path)
        write_json(out / "lock.json", dict(files=hashes, rules=file_hash(out / "rules.json")))
        index["lock_sha256"] = file_hash(out / "lock.json")
        index["fit_sha256"] = file_hash(out / "fit-comparison.json")
        for ds in DATASETS:
            models = {f"{f}_{s}": {w: net.to(device) for w, net in pair.items()}
                      for (d, f, s), pair in pairs.items() if d == ds}
            index["sets"][ds] = score_set(ds, work[ds], out / f"{ds}-actions.json",
                                          hashes[ds], models, device, out)
    write_json(out / "manifest.json", index)
    return file_hash(out / "manifest.json")


def validate_run(directory, digest):
    path = directory / "manifest.json"
    guard(file_hash(path) == digest, "unexpected input manifest")
    index = json.loads(path.read_bytes())
    guard(index.get("run") == "independent-rerun" and
          file_hash(directory / "lock.json") == index.get("lock_sha256") and
          file_hash(directory / "fit-comparison.json") == index.get("fit_sha256"),
          "mixed run provenance")
    lock = json.loads((directory / "lock.json").read_bytes())
    rules = directory / "rules.json"
    guard(file_hash(rules) == lock["rules"] and
          all(file_hash(directory / f"{ds}-actions.json") == lock["files"][ds]
              for ds in DATASETS), "changed decisions")
    return rules, lock


def summarize_rerun(directory, out, digest):
    """The archived paper command remains bound to its original inputs."""
    import replay_heldout
    rules, lock = validate_run(directory, digest)
    results = replay_heldout.summarize(logs.batches(directory, rules, digest))
    tables = replay_heldout.tabulate(*results)
    out.mkdir(parents=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(out / "provenance.json", dict(kind="independent-rerun", manifest=digest,
                                             rules=lock["rules"]))
