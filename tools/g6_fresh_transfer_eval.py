from __future__ import annotations
import argparse, csv, hashlib, json, random, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "temporal_review").is_dir():
    ROOT = Path(__file__).resolve().parent / "repo"
import sys
sys.path.insert(0, str(ROOT))
from temporal_review.public_loader import block
from temporal_review.standard_training import StandardPredictor, StandardSpec, FAMILY

BS = 32
SEEDS = (2024, 2025, 2026)
WINDOWS = (2, 10)
BOOT = 2000

def need(v, f):
    if not v: raise ValueError(f)

def canon(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)
def digest(p): return hashlib.file_digest(Path(p).open("rb"), "sha256").hexdigest()
def unit_means(values, units):
    groups = defaultdict(list)
    for v,u in zip(values,units,strict=True): groups[str(u)].append(float(v))
    return np.asarray([np.mean(groups[k]) for k in sorted(groups)], dtype=np.float64)
def aggregate(values, units): return float(np.mean(unit_means(values, units)))
def bootstrap(values, seed):
    a=np.asarray(values,dtype=np.float64); rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(a),size=(BOOT,len(a)))
    b=a[draws].mean(axis=1)
    return {"estimate":float(a.mean()),"lo":float(np.quantile(b,.025)),"hi":float(np.quantile(b,.975)),"units":int(len(a)),"seed":int(seed),"replicates":BOOT}

def score(model, frames, window, device):
    hist=frames[:,8:10] if window==2 else frames[:,:10]
    target=frames[:,10:]
    out=[]; model.eval()
    with torch.no_grad():
        for i in range(0,len(frames),BS):
            x=torch.from_numpy(np.ascontiguousarray(hist[i:i+BS])).to(device)
            y=torch.from_numpy(np.ascontiguousarray(target[i:i+BS])).to(device)
            pred=model(x)
            need(tuple(pred.shape)==tuple(y.shape),"prediction shape")
            out.append((pred.double()-y.double()).square().mean((2,3,4)).cpu().numpy())
    return np.concatenate(out,axis=0)

def load_model(run_dir, seed, window, step, device):
    run=json.loads((run_dir/'run.json').read_bytes())
    spec=StandardSpec(FAMILY, window, seed, "MovingMNIST", run["split_manifest_sha256"], run["config_sha256"])
    model=StandardPredictor(spec)
    path=run_dir/f"{step:04d}.pt"
    need(path.is_file(),str(path))
    payload=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(payload["model"],strict=True)
    model=model.to(device).eval()
    return model,run
def checkpoint_ready_seconds(run_dir, step):
    run=json.loads((run_dir/'run.json').read_bytes())
    ready=run.get('result',{}).get('ready',[])
    for record in ready:
        if int(record.get('step',-1))==step:
            return float(record['ready_s'])
    raise ValueError(f'missing ready time {run_dir} {step}')

def shuffle_seed(row, repeat):
    payload={"rule":"g6-standard-shuffle-v1","base_seed":2024,"dataset":"MovingMNIST","split":"select","group_id":row["unit"],"sample_id":row["sample_id"],"origin":int(row.get("origin",9)),"repeat":repeat}
    return int.from_bytes(hashlib.sha256(canon(payload).encode()).digest()[:8],"big")
def permutations(rows):
    allp=[]
    for row in rows:
        used=set(); rp=[]
        for repeat in range(1,6):
            rng=random.Random(shuffle_seed(row,repeat))
            while True:
                p=tuple(rng.sample(range(8),8))
                if p!=tuple(range(8)) and p not in used: used.add(p);rp.append(p);break
        allp.append(rp)
    return np.asarray(allp,dtype=np.int64)

def make_row(seed, policy, budget, window, selected, errors, units, screen_s, pilot_s, shuffle_s, clean_s, feasible, costs):
    values=errors[window].mean(axis=1)
    fixed=min(aggregate(errors[2].mean(axis=1),units),aggregate(errors[10].mean(axis=1),units))
    per=np.minimum(errors[2].mean(axis=1),errors[10].mean(axis=1))
    return {"seed":seed,"policy":policy,"budget":budget,"window":window,"mse":aggregate(values,units),"fixed_window_oracle_mse":fixed,"aggregate_point_regret":aggregate(values,units)-fixed,"per_sample_oracle_regret":float(np.mean(values-per)),"bootstrap_mse_by_unit":bootstrap(unit_means(values,units),seed),"step_mse":[float(v) for v in errors[window].mean(axis=0)],"selected":selected,"screen_s":screen_s,"pilot_s":pilot_s,"shuffle_s":shuffle_s,"clean_s":clean_s,"wall_clock_feasible":feasible,"cost_rule":costs}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True);p.add_argument('--fresh-root',type=Path,required=True);p.add_argument('--runs-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
 out=a.output.resolve();need(not out.exists(),"output exists");out.mkdir(parents=True)
 device=torch.device(a.device); need(device.type!='cuda' or torch.cuda.is_available(),"cuda unavailable")
 fresh_meta=json.loads((a.fresh_root/'render-manifest.json').read_bytes()); need(fresh_meta['status']=='ok',"fresh render status")
 audit=json.loads((a.fresh_root/'hash-audit.json').read_bytes()); need(audit['intersections']['author_whole']==0 and audit['intersections']['author_tail']==0 and audit['intersections']['author_future']==0,"fresh hash overlap")
 select_rows,select_pixels=block(a.data_root,'MovingMNIST','select'); select_pixels=np.asarray(select_pixels,dtype=np.float32)
 models={};
 for seed in SEEDS:
  for w in WINDOWS:
   d=a.runs_root/f'g5-standard-formal-MovingMNIST-seed{seed}-w{w}'
   m,_=load_model(d,seed,w,3000,device);models[seed,w]=m
 units=[r['unit'] for r in select_rows]; perm=permutations(select_rows); decisions=[];started=time.perf_counter()
 for seed in SEEDS:
  long=models[seed,10]
  t=time.perf_counter(); clean=score(long,select_pixels,10,device).mean(axis=1); clean_s=time.perf_counter()-t
  target=select_pixels[:,10:]; history=select_pixels[:,:10]; vals=[]; t=time.perf_counter()
  for rep in range(5):
   variant=history.copy();variant[:,:8]=history[np.arange(len(history))[:,None],perm[:,rep]]
   vals.append(score(long,np.concatenate([variant,target],axis=1),10,device).mean(axis=1))
  shuffle_s=time.perf_counter()-t; sh=np.stack(vals,axis=1); copy=np.repeat(select_pixels[:,9:10],10,axis=1); copy_mse=((copy-target).astype(np.float64)**2).mean((1,2,3,4)); signal=aggregate(sh.mean(axis=1),units)-aggregate(clean,units); threshold=.05*aggregate(copy_mse,units)
  short150,_=load_model(a.runs_root/f'g5-standard-formal-MovingMNIST-seed{seed}-w2',seed,2,150,device)
  long150,_=load_model(a.runs_root/f'g5-standard-formal-MovingMNIST-seed{seed}-w10',seed,10,150,device)
  t=time.perf_counter(); pilot_short=score(short150,select_pixels,2,device).mean(axis=1); pilot_s=time.perf_counter()-t
  t=time.perf_counter(); pilot_long=score(long150,select_pixels,10,device).mean(axis=1); pilot_long_s=time.perf_counter()-t
  clean_window=2 if aggregate(pilot_short,units)<aggregate(pilot_long,units) else 10
  pilot_fit_s=checkpoint_ready_seconds(a.runs_root/f'g5-standard-formal-MovingMNIST-seed{seed}-w2',150)+checkpoint_ready_seconds(a.runs_root/f'g5-standard-formal-MovingMNIST-seed{seed}-w10',150)
  pilot_total_s=pilot_fit_s+pilot_s+pilot_long_s
  feasible=(pilot_total_s <= (shuffle_s+clean_s)*1.05)
  decisions.append({"seed":seed,"shuffle_signal":signal,"shuffle_threshold_0":0.0,"shuffle_threshold_5pct":threshold,"shuffle_choose_window_0":10 if signal>0 else 2,"shuffle_choose_window_5pct":10 if signal>threshold else 2,"clean150_choose_window":clean_window,"shuffle_s":shuffle_s,"clean_s":clean_s,"pilot_short_s":pilot_s,"pilot_long_s":pilot_long_s,"pilot_fit_s":pilot_fit_s,"pilot_total_s":pilot_total_s,"screen_s":shuffle_s+clean_s,"wall_clock_feasible":bool(feasible),"pilot_updates":150,"pilot_compares":"0150-step short vs 0150-step long; selected window scored with 3000-step checkpoint"})
 (out/'freeze.json').write_text(json.dumps({"schema":"G6-fresh-transfer-freeze-v1","status":"ok","roster_opened_after_freeze":False,"decisions":decisions,"fresh_root":str(a.fresh_root)},sort_keys=True,separators=(',',':')))
 fresh=np.load(a.fresh_root/'MovingMNIST.npy',mmap_mode='r',allow_pickle=False).astype(np.float32,copy=False); fresh_rows=[json.loads(x) for x in (a.fresh_root/'MovingMNIST.jsonl').read_text().splitlines()];need(fresh.shape==(256,20,1,64,64) and len(fresh_rows)==len(fresh),"fresh shape"); fresh_units=[r['unit'] for r in fresh_rows]; rows=[]
 for d in decisions:
  seed=d['seed']; errors={w:score(models[seed,w],fresh,w,device) for w in WINDOWS}
  for policy,w in [("locked-5-shuffle-0",d['shuffle_choose_window_0']),("locked-5-shuffle-5pct",d['shuffle_choose_window_5pct']),("clean-150-pilot",d['clean150_choose_window']),("always-long",10)]:
   rows.append(make_row(seed,policy,"matched-update",w,w,errors,fresh_units,d['screen_s'],d['pilot_total_s'],d['shuffle_s'],d['clean_s'],True,"registered-update"))
   if policy!="always-long":
    rows.append(make_row(seed,policy,"matched-wall-clock",w,w,errors,fresh_units,d['screen_s'],d['pilot_total_s'],d['shuffle_s'],d['clean_s'],bool(d['wall_clock_feasible']),"pilot_total <= shuffle_screen + 5%"))
 (out/'metrics.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':')))
 with (out/'metrics.csv').open('w',newline='') as f:
  fields=['seed','policy','budget','window','mse','fixed_window_oracle_mse','aggregate_point_regret','per_sample_oracle_regret','selected','wall_clock_feasible','screen_s','pilot_s','shuffle_s','clean_s'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rows])
 summary={"schema":"G6-fresh-transfer-summary-v1","status":"ok","roster_rows":len(fresh_rows),"roster_units":len(set(fresh_units)),"decisions":decisions,"rows":rows,"fresh_npy_sha256":digest(a.fresh_root/'MovingMNIST.npy'),"fresh_jsonl_sha256":digest(a.fresh_root/'MovingMNIST.jsonl'),"elapsed_s":time.perf_counter()-started}
 (out/'policy_summary.json').write_text(json.dumps(summary,sort_keys=True,separators=(',',':')));print(json.dumps({"status":"ok","roster_rows":len(fresh_rows),"policy_rows":len(rows),"output":str(out)},sort_keys=True))
if __name__=='__main__': main()
