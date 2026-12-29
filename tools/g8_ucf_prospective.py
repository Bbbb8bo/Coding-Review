"""Prospective UCF101 policy experiment with a frozen assessment boundary."""
from __future__ import annotations
import argparse, csv, hashlib, json, random, time, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_review.standard_training import StandardPredictor, StandardSpec, FAMILY
from temporal_review.simvp_v2_gsta import SimVPConfig, architecture_manifest

SEEDS = (2024, 2025, 2026)
WINDOWS = (2, 10)
BATCH = 8
UPDATES = 3000
CHECKPOINTS = (150, 3000)
THRESHOLD = 0.05
BOOT = 2000

def need(ok, field):
    if not ok: raise ValueError(field)

def sha_file(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def json_hash(value): return hashlib.sha256(canon(value)).hexdigest()

def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, sort_keys=True, separators=(",", ":"), allow_nan=False)

def load_cache(path, role):
    path = Path(path).resolve(strict=True)
    meta_path, rows_path, frame_path = path/"metadata.json", path/"rows.jsonl", path/"frames.npy"
    need(meta_path.is_file() and rows_path.is_file() and frame_path.is_file(), "cache files")
    meta = json.loads(meta_path.read_bytes())
    need(meta.get("role") == role, "cache role")
    rows = [json.loads(x) for x in rows_path.read_text(encoding="utf-8").splitlines() if x]
    frames = np.load(frame_path, mmap_mode="r", allow_pickle=False)
    need(frames.dtype == np.dtype("float32") and frames.ndim == 5 and tuple(frames.shape[1:]) == (20,1,64,64), "cache shape")
    need(len(rows) == len(frames) > 0 and len({r["sample_id"] for r in rows}) == len(rows), "cache rows")
    for i, row in enumerate(rows):
        role_ok = row.get("role") == role or (role == "untouched_assess" and row.get("role") == "untouched_assess_v2")
        need(row.get("position") == i and role_ok and row.get("unit"), "cache order")
    need(float(frames.min()) >= 0 and float(frames.max()) <= 1, "cache range")
    need(meta.get("frames_sha256") == sha_file(frame_path) and meta.get("rows_sha256") == sha_file(rows_path), "cache digest")
    return rows, frames, {"metadata_sha256": sha_file(meta_path), "rows_sha256": sha_file(rows_path), "frames_sha256": sha_file(frame_path), "metadata": meta}

def train_order(size, seed):
    out, epoch = [], 0
    while len(out) < UPDATES * BATCH:
        values = list(range(size)); random.Random(seed*1000003 + epoch*9176 + 811).shuffle(values)
        usable = (len(values) // BATCH) * BATCH
        out.extend(values[:usable]); epoch += 1
    out = out[:UPDATES*BATCH]
    for i in range(0, len(out), BATCH): need(len(set(out[i:i+BATCH])) == BATCH, "order batch")
    return out

def make_model(seed, window, config_sha):
    bundle_sha = hashlib.sha256(b"g8-ucf101-cache-v1").hexdigest()
    spec = StandardSpec(FAMILY, int(window), int(seed), "UCF101", bundle_sha, config_sha)
    return StandardPredictor(spec)

def save_checkpoint(folder, model, step, seed, window, order_sha):
    target = folder/f"checkpoint-{step:04d}.pt"
    with target.open("xb") as f:
        torch.save({"model": model.state_dict(), "step": step, "seed": seed, "window": window, "order_sha256": order_sha}, f)
        f.flush()
    return sha_file(target)

def train_case(frames, rows, seed, window, out, config_sha, device):
    out = Path(out); need(not out.exists(), "output exists"); out.mkdir(parents=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(seed)
    order = train_order(len(rows), seed); order_sha = json_hash(order)
    model = make_model(seed, window, config_sha).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    started = time.perf_counter(); checkpoints = {}; step150_s = None; trace = []
    for step in range(1, UPDATES+1):
        idx = order[(step-1)*BATCH:step*BATCH]
        sample = np.asarray(frames[idx], dtype=np.float32)
        history = sample[:,8:10] if window == 2 else sample[:,:10]
        target = torch.from_numpy(np.ascontiguousarray(sample[:,10:])).to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model.forward_with_logits(torch.from_numpy(np.ascontiguousarray(history)).to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        need(bool(torch.isfinite(loss).item()), "training loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True, foreach=False); opt.step()
        if step in CHECKPOINTS:
            elapsed = time.perf_counter()-started; checkpoints[str(step)] = {"sha256": save_checkpoint(out, model, step, seed, window, order_sha), "elapsed_s": elapsed}
            if step == 150: step150_s = elapsed
        if step % 150 == 0: trace.append({"step": step, "loss": float(loss.detach().cpu())})
    result = {"schema":"g8_ucf101_standard_run_v1", "status":"ok", "dataset":"UCF101", "seed":seed, "window":window, "updates":UPDATES, "device":str(device), "batch_size":BATCH, "config_sha256":config_sha, "train_rows_sha256":json_hash([r["sample_id"] for r in rows]), "train_order_sha256":order_sha, "model":architecture_manifest(SimVPConfig("UCF101", window)), "checkpoints":checkpoints, "step150_s":step150_s, "elapsed_s":time.perf_counter()-started, "loss_trace":trace}
    write_json(out/"run.json", result); return result

@torch.no_grad()
def score(model, frames, window, device):
    model.eval(); pieces=[]
    for start in range(0, len(frames), BATCH):
        sample=np.asarray(frames[start:start+BATCH], dtype=np.float32)
        history=sample[:,8:10] if window==2 else sample[:,:10]
        target=torch.from_numpy(np.ascontiguousarray(sample[:,10:])).to(device)
        pred=model(torch.from_numpy(np.ascontiguousarray(history)).to(device))
        pieces.append((pred.double()-target.double()).square().mean((2,3,4)).cpu().numpy())
    out=np.concatenate(pieces, axis=0)
    need(out.shape==(len(frames),10) and bool(np.isfinite(out).all()), "score")
    return out

def load_checkpoint(folder, seed, window, config_sha, device, step):
    model=make_model(seed, window, config_sha)
    payload=torch.load(Path(folder)/f"checkpoint-{step:04d}.pt", map_location="cpu", weights_only=False)
    need(payload.get("step")==step and payload.get("seed")==seed and payload.get("window")==window, "checkpoint binding")
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()

def unit_mean(values, units):
    grouped=defaultdict(list)
    for value, unit in zip(values, units, strict=True): grouped[str(unit)].append(float(value))
    return float(np.mean([np.mean(v) for v in grouped.values()]))

def permutations(rows):
    result=[]
    for row in rows:
        current=[]
        for repeat in range(1,6):
            seed=int.from_bytes(hashlib.sha256(canon({"rule":"g8-ucf-shuffle-v1","sample":row["sample_id"],"repeat":repeat})).digest()[:8],"big")
            p=tuple(random.Random(seed).sample(range(8),8))
            while p==tuple(range(8)): p=tuple(random.Random(seed+repeat).sample(range(8),8))
            current.append(p)
        result.append(current)
    return np.asarray(result,dtype=np.int64)

def freeze(args):
    output=Path(args.output).resolve(); need(not output.exists(), "freeze output exists"); output.mkdir(parents=True)
    train_rows, train_frames, train_hash=load_cache(args.train_cache,"train")
    select_rows, select_frames, select_hash=load_cache(args.select_cache,"selection")
    config_sha=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(); device=torch.device(args.device)
    motion=np.concatenate([np.asarray(train_frames),np.asarray(select_frames)],axis=0)
    motion_values=np.abs(np.diff(motion[:,:10],axis=1)).mean(axis=(1,2,3,4)); cuts=[float(np.quantile(motion_values,1/3)),float(np.quantile(motion_values,2/3))]
    decisions=[]; timings=[]
    for seed in SEEDS:
        short_dir=Path(args.runs_root)/f"seed{seed}-w2"; long_dir=Path(args.runs_root)/f"seed{seed}-w10"
        long=load_checkpoint(long_dir,seed,10,config_sha,device,3000); short=load_checkpoint(short_dir,seed,2,config_sha,device,150)
        t0=time.perf_counter(); clean_long=score(long,select_frames,10,device); clean_s=time.perf_counter()-t0
        base=np.asarray(select_frames).copy(); perms=permutations(select_rows); shuffled=[]
        for repeat in range(5):
            variant=base.copy(); variant[:,:8]=base[np.arange(len(base))[:,None],perms[:,repeat]]; shuffled.append(score(long,variant,10,device))
        shuffle_s=time.perf_counter()-t0-clean_s; shuffled_mean=np.stack(shuffled,axis=1).mean(axis=1)
        copy=np.repeat(base[:,9:10],10,axis=1); copy_mse=((copy.astype(np.float64)-base[:,10:].astype(np.float64))**2).mean(axis=(1,2,3,4)); units=[r["unit"] for r in select_rows]
        signal=unit_mean(shuffled_mean.mean(axis=1),units)-unit_mean(clean_long.mean(axis=1),units); cmean=unit_mean(copy_mse,units); ratio=signal/cmean if cmean else float("inf")
        t1=time.perf_counter(); pilot=score(short,select_frames,2,device); pilot_select_s=time.perf_counter()-t1
        sm=unit_mean(pilot.mean(axis=1),units); lm=unit_mean(clean_long.mean(axis=1),units); clean_window=2 if sm<lm else 10
        short_run=json.loads((short_dir/"run.json").read_text(encoding="utf-8")); shuffle_total=float(clean_s+shuffle_s); clean_total=float(short_run["step150_s"]+pilot_select_s)
        decisions.append({"seed":seed,"shuffle_signal":signal,"copy_mse":cmean,"shuffle_ratio":ratio,"shuffle_threshold":THRESHOLD,"shuffle_window":10 if ratio>=THRESHOLD else 2,"clean_pilot_window":clean_window,"clean_pilot_short_mse":sm,"clean_pilot_long_mse":lm,"shuffle_screen_s":shuffle_total,"clean_pilot_screen_s":clean_total,"wall_clock_feasible":clean_total<=shuffle_total*1.05,"pilot_updates":150})
        timings.append({"seed":seed,"shuffle_s":shuffle_total,"clean_pilot_s":clean_total})
    manifest={"schema":"g8_ucf101_prospective_freeze_v1","status":"frozen","dataset":"UCF101","train_rows":len(train_rows),"select_rows":len(select_rows),"seeds":list(SEEDS),"windows":list(WINDOWS),"updates":UPDATES,"threshold":THRESHOLD,"policies":["always-short","always-long","locked-5-shuffle","clean-150-pilot"],"config_sha256":config_sha,"architecture":architecture_manifest(SimVPConfig("UCF101",10)),"train_cache":train_hash,"select_cache":select_hash,"decisions":decisions,"timings":timings,"motion_cutpoints":cuts,"assessment_opened":False,"source_commit":"G8-local-prospective-v1"}
    write_json(output/"freeze-manifest.json",manifest); print(json.dumps({"status":"frozen","output":str(output),"decisions":decisions},sort_keys=True))

def bootstrap(values, seed):
    a=np.asarray(values,dtype=np.float64); rng=np.random.default_rng(seed); draws=rng.integers(0,len(a),size=(BOOT,len(a))); means=a[draws].mean(axis=1)
    return float(a.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))

def write_csv(path, rows):
    need(bool(rows), path); fields=list(rows[0])
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def evaluate(args):
    freeze_path=Path(args.freeze).resolve(strict=True); freeze=json.loads(freeze_path.read_bytes()); need(freeze.get("status")=="frozen" and freeze.get("assessment_opened") is False,"freeze status")
    test_rows,test_frames,test_hash=load_cache(args.test_cache,"untouched_assess"); need(len(test_rows)==303 and len({r["unit"] for r in test_rows})==101,"assessment roster")
    output=Path(args.output).resolve(); need(not output.exists(),"evaluation output exists"); output.mkdir(parents=True)
    device=torch.device(args.device); config_sha=freeze["config_sha256"]; decisions={int(x["seed"]):x for x in freeze["decisions"]}; units=[r["unit"] for r in test_rows]
    motion=np.abs(np.diff(np.asarray(test_frames)[:,:10],axis=1)).mean(axis=(1,2,3,4)); lo,hi=freeze["motion_cutpoints"]; strata=["low" if x<lo else "high" if x>=hi else "middle" for x in motion]
    step_rows=[]; clip_rows=[]; action_rows=[]; costs=[]; cis=[]; inference_timing={}
    for seed in SEEDS:
        short=load_checkpoint(Path(args.runs_root)/f"seed{seed}-w2",seed,2,config_sha,device,3000); long=load_checkpoint(Path(args.runs_root)/f"seed{seed}-w10",seed,10,config_sha,device,3000)
        t_short=time.perf_counter(); short_errors=score(short,test_frames,2,device); short_inference_s=time.perf_counter()-t_short
        t_long=time.perf_counter(); long_errors=score(long,test_frames,10,device); long_inference_s=time.perf_counter()-t_long
        errors={2:short_errors,10:long_errors}; inference_timing[seed]={"short_s":float(short_inference_s),"long_s":float(long_inference_s),"total_s":float(short_inference_s+long_inference_s)}; fixed_oracle=min(unit_mean(errors[2].mean(axis=1),units),unit_mean(errors[10].mean(axis=1),units)); chosen_windows={"always-short":2,"always-long":10,"locked-5-shuffle":int(decisions[seed]["shuffle_window"]),"clean-150-pilot":int(decisions[seed]["clean_pilot_window"])}
        for policy,window in chosen_windows.items():
            chosen=errors[window]; clip_mean=chosen.mean(axis=1); clip_oracle=np.minimum(errors[2].mean(axis=1),errors[10].mean(axis=1)); aggregate=unit_mean(clip_mean,units); aggregate_regret=aggregate-fixed_oracle; per_clip=float(np.mean(clip_mean-clip_oracle))
            for i,row in enumerate(test_rows):
                clip_rows.append({"seed":seed,"policy":policy,"sample_id":row["sample_id"],"action":row["unit"],"fps":row.get("fps","unknown"),"motion_stratum":strata[i],"chosen_window":window,"mse":float(clip_mean[i]),"clip_oracle_regret":float(clip_mean[i]-clip_oracle[i])})
                for step,value in enumerate(chosen[i],1): step_rows.append({"seed":seed,"policy":policy,"sample_id":row["sample_id"],"action":row["unit"],"forecast_step":step,"mse":float(value)})
            action_values=[]
            for action in sorted(set(units)):
                idx=[i for i,u in enumerate(units) if u==action]; reg=float(np.mean(clip_mean[idx]-clip_oracle[idx])); action_values.append(reg); action_rows.append({"seed":seed,"policy":policy,"action":action,"sample_count":len(idx),"mse":float(np.mean(clip_mean[idx])),"clip_oracle_regret":reg})
            mean,low,high=bootstrap(action_values,8000+seed+len(policy)); cis.append({"seed":seed,"policy":policy,"bootstrap_unit":"action","mean_regret":mean,"lo":low,"hi":high,"aggregate_point_regret":aggregate_regret,"per_clip_oracle_regret":per_clip})
            screen_s=0.0 if policy.startswith("always") else float(decisions[seed]["shuffle_screen_s"] if policy=="locked-5-shuffle" else decisions[seed]["clean_pilot_screen_s"])
            train_s=0.0
            for w in (2,10):
                run_path=Path(args.runs_root)/f"seed{seed}-w{w}"/"run.json"
                if run_path.is_file(): train_s += float(json.loads(run_path.read_text(encoding="utf-8")).get("elapsed_s",0.0))
            timing=inference_timing[seed]
            costs.append({"seed":seed,"policy":policy,"budget":"matched-update","training_updates":UPDATES,"training_s":train_s,"screen_s":screen_s,"assessment_inference_s":timing["total_s"],"assessment_inference_short_s":timing["short_s"],"assessment_inference_long_s":timing["long_s"],"wall_clock_feasible":True})
            costs.append({"seed":seed,"policy":policy,"budget":"matched-wall-clock","training_updates":UPDATES,"training_s":train_s,"screen_s":screen_s,"assessment_inference_s":timing["total_s"],"assessment_inference_short_s":timing["short_s"],"assessment_inference_long_s":timing["long_s"],"wall_clock_feasible":bool(policy!="clean-150-pilot" or decisions[seed]["wall_clock_feasible"])})
    write_csv(output/"evaluation-metrics-step.csv",step_rows); write_csv(output/"evaluation-metrics-clip.csv",clip_rows); write_csv(output/"evaluation-metrics-action.csv",action_rows); write_csv(output/"bootstrap-ci.csv",cis); write_csv(output/"policy-costs.csv",costs)
    result={"schema":"g8_ucf101_prospective_evaluation_v2","status":"ok","freeze_sha256":sha_file(freeze_path),"test_cache":test_hash,"row_count":len(test_rows),"action_count":len(set(units)),"assessment_inference_s":inference_timing,"files":{p.name:sha_file(p) for p in output.iterdir() if p.is_file()}}
    write_json(output/"run.json",result); print(json.dumps({"status":"ok","rows":len(test_rows),"output":str(output)},sort_keys=True))

def train(args):
    rows,frames,_=load_cache(args.train_cache,"train"); config_sha=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(); device=torch.device(args.device); Path(args.runs_root).mkdir(parents=True,exist_ok=True); reports=[]
    for seed in SEEDS:
        for window in WINDOWS: reports.append(train_case(frames,rows,seed,window,Path(args.runs_root)/f"seed{seed}-w{window}",config_sha,device))
    write_json(Path(args.runs_root)/"training-matrix.json",{"schema":"g8_ucf101_training_matrix_v1","status":"ok","runs":reports,"config_sha256":config_sha}); print(json.dumps({"status":"ok","runs":len(reports)},sort_keys=True))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="mode",required=True)
    t=sub.add_parser("train"); t.add_argument("--train-cache",type=Path,required=True); t.add_argument("--runs-root",type=Path,required=True); t.add_argument("--config",type=Path,required=True); t.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    f=sub.add_parser("freeze"); f.add_argument("--train-cache",type=Path,required=True); f.add_argument("--select-cache",type=Path,required=True); f.add_argument("--runs-root",type=Path,required=True); f.add_argument("--output",type=Path,required=True); f.add_argument("--config",type=Path,required=True); f.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    e=sub.add_parser("evaluate"); e.add_argument("--test-cache",type=Path,required=True); e.add_argument("--runs-root",type=Path,required=True); e.add_argument("--freeze",type=Path,required=True); e.add_argument("--output",type=Path,required=True); e.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args(); {"train":train,"freeze":freeze,"evaluate":evaluate}[args.mode](args)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(json.dumps({"status":"failed","error_type":type(exc).__name__,"error":str(exc)},sort_keys=True)); raise
