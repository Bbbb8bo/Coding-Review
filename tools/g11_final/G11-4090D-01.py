#!/usr/bin/env python3
"""G11 independent-cohort UCF101 deployment entry point.

Modes are preflight, cache, select, assess, and smoke. ``cache`` decodes only
roster members. ``select`` freezes five policies on the selection cohort.
``assess`` consumes that immutable freeze and scores the disjoint cohort.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "repo"
if REPO.is_dir(): sys.path.insert(0, str(REPO))
ARCHIVE_SHA = "ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55"
SEEDS=(2024,2025,2026); WINDOWS=(2,10); BATCH=8; BOOT=4000

def need(ok, field):
    if not ok: raise ValueError(field)
def sha_file(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def canon(v): return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
def write_json(path,v):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f: json.dump(v,f,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def load_roster(path):
    p=Path(path).resolve(strict=True); x=json.loads(p.read_bytes()); r=x.get("rows",[])
    need(x.get("schema")=="g11_ucf101_independent_roster_v1","roster schema")
    need(len(r)==202 and sum(a.get("role")=="selection" for a in r)==101 and sum(a.get("role")=="assessment" for a in r)==101,"roster count")
    need(len({a["name"] for a in r})==202 and len({a["action"] for a in r})==101,"roster identity")
    for action in {a["action"] for a in r}:
        q=[a for a in r if a["action"]==action]; need(len(q)==2 and len({a["group"] for a in q})==2 and {a["role"] for a in q}=={"selection","assessment"},"roster groups")
    return x,r,p

def preflight(args):
    roster,rows,rp=load_roster(args.roster)
    archive=Path(args.archive).resolve(strict=True) if args.archive else None
    if archive:
        need(sha_file(archive)==ARCHIVE_SHA,"archive sha")
    out={"schema":"g11_preflight_v1","status":"ok","roster_sha256":sha_file(rp),"archive_sha256":sha_file(archive) if archive else None,"archive_expected_sha256":ARCHIVE_SHA,"rows":len(rows),"selection":sum(r["role"]=="selection" for r in rows),"assessment":sum(r["role"]=="assessment" for r in rows),"environment":{"python":platform.python_version(),"platform":platform.platform()},"gpu_started":False}
    print(json.dumps(out,sort_keys=True))

def cache(args):
    roster,all_rows,rp=load_roster(args.roster); role=args.role
    rows=[r for r in all_rows if r["role"]==role]; need(len(rows)==101,"cache role count")
    archive=Path(args.archive).resolve(strict=True); need(sha_file(archive)==ARCHIVE_SHA,"archive sha")
    destination=Path(args.output).resolve(); need(not destination.exists(),"cache exists"); destination.mkdir(parents=True)
    # Decode with the existing audited engineering decoder. No expected pixel hashes
    # are supplied by the metadata roster, so hashes are captured at first decode.
    try:
        from temporal_review import ucf_engineering as eng
        ffmpeg=eng.resolve_ffmpeg(args.ffmpeg)
        library=args.library or eng.resolve_archive_library(None)
        begin=time.monotonic(); frames=[]; cached=[]
        with archive.open("rb",buffering=0) as stream:
            size=archive.stat().st_size
            for pos,row in enumerate(rows):
                need(time.monotonic()-begin < args.limit_seconds,"cache deadline")
                m=row["member"]; member=eng.Member(row["name"],int(m["offset"]),int(m["header_size"]),int(m["packed"]),int(m["unpacked"]),m["crc"],int(m["method"]))
                avi=eng.extract(stream,member,frozenset({member}),size,library,time.monotonic()+args.limit_seconds-(time.monotonic()-begin))
                try:
                    history,future,seal=eng.process(avi,ffmpeg,time.monotonic()+args.limit_seconds-(time.monotonic()-begin))
                except Exception as exc:
                    raise ValueError(f"{row['name']} {exc}") from exc
                clip=np.concatenate((history,future),axis=0).astype(np.float32)/np.float32(255)
                cached_row=dict(row); cached_row.update({"position":pos,"fps":f"{seal['rate']}/{seal['scale']}","lo":seal["lo"],"avi_sha256":seal["avi_sha"],"clip_sha256_uint8":seal["clip_sha"],"history_sha256_uint8":seal["hist_sha"],"tail_sha256_uint8":seal["tail_sha"],"future_sha256_uint8":seal["future_sha"]})
                frames.append(clip); cached.append(cached_row)
        array=np.stack(frames).astype(np.float32,copy=False)
        with (destination/"frames.npy").open("xb") as f: np.save(f,array,allow_pickle=False); f.flush(); os.fsync(f.fileno())
        with (destination/"rows.jsonl").open("x",encoding="utf-8",newline="\n") as f:
            for row in cached: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n")
        meta={"schema":"g11_cache_v1","role":role,"rows":len(cached),"shape":list(array.shape),"dtype":"float32","roster_sha256":sha_file(rp),"frames_sha256":sha_file(destination/"frames.npy"),"rows_sha256":sha_file(destination/"rows.jsonl"),"elapsed_s":time.monotonic()-begin}
        (destination/"metadata.json").write_bytes(canon(meta)+b"\n")
        print(json.dumps({"status":"ok","role":role,"rows":len(cached),"output":str(destination),"elapsed_s":meta["elapsed_s"]},sort_keys=True))
    except BaseException:
        raise

def load_cache(path, role):
    p=Path(path).resolve(strict=True); meta=json.loads((p/"metadata.json").read_bytes()); need(meta.get("role")==role,"cache role")
    rows=[json.loads(x) for x in (p/"rows.jsonl").read_text(encoding="utf-8").splitlines() if x]; frames=np.load(p/"frames.npy",mmap_mode="r",allow_pickle=False)
    need(frames.dtype==np.float32 and frames.shape==(len(rows),20,1,64,64),"cache shape"); need(len(rows)==101,"cache rows"); return rows,frames,meta

def g9_module():
    import importlib.util
    path=ROOT/"repo"/"tools"/"g9_ucf_capacity.py"
    if not path.is_file(): path=Path(__file__).resolve().parents[2]/"repo"/"tools"/"g9_ucf_capacity.py"
    spec=importlib.util.spec_from_file_location("g9_ucf_capacity",path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def unit_mean(v,u):
    d=defaultdict(list)
    for x,k in zip(v,u,strict=True): d[str(k)].append(float(x))
    return float(np.mean([np.mean(x) for x in d.values()]))
def bootstrap(values,seed):
    a=np.asarray(values,dtype=float); rng=np.random.default_rng(seed); draws=rng.integers(0,len(a),size=(BOOT,len(a))); means=a[draws].mean(1); return float(a.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))

def load_bound_checkpoint(g, folder, seed, window, config_sha, device, step):
    """Load a capacity-matched checkpoint with legacy-manifest tolerance."""
    import torch
    folder = Path(folder)
    run_path = folder / "run.json"
    checkpoint_path = folder / f"checkpoint-{step:04d}.pt"
    need(run_path.is_file() and checkpoint_path.is_file(), "checkpoint files")
    run = json.loads(run_path.read_bytes())
    need(run.get("schema") == "g9_ucf101_capacity_run_v1" and run.get("family") == g.CAPACITY_FAMILY, "run binding")
    need(run.get("config_sha256") == config_sha and int(run.get("updates", -1)) == 3000, "run config binding")
    expected = run.get("checkpoints", {}).get(str(step), {}).get("sha256")
    need(isinstance(expected, str) and expected == sha_file(checkpoint_path), "checkpoint hash")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    need(payload.get("step") == step and payload.get("seed") == seed and payload.get("window") == window, "checkpoint identity")
    need(payload.get("family") == g.CAPACITY_FAMILY, "checkpoint family")
    model = g.make_model(seed, window, config_sha)
    need(int(payload.get("parameters", -1)) == int(model.capacity()["total"]), "checkpoint parameter count")
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()

def model_paths(args,seed,window,step): return Path(args.runs_root)/f"seed{seed}-w{window}",step

def select(args):
    g=g9_module(); rows,frames,meta=load_cache(args.select_cache,"selection"); config_sha=args.config_sha256 or sha_file(args.config); need(len(config_sha)==64,"config sha"); device=__import__('torch').device(args.device); units=[r["unit"] for r in rows]; result_rows=[]; decisions=[]; started=time.perf_counter()
    for seed in SEEDS:
        screen_start=time.perf_counter(); short3000=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w2",seed,2,config_sha,device,3000); long3000=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w10",seed,10,config_sha,device,3000); short150=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w2",seed,2,config_sha,device,150); long150=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w10",seed,10,config_sha,device,150)
        t=time.perf_counter(); e2=g.score(short3000,frames,2,device); e10=g.score(long3000,frames,10,device); clean_s=time.perf_counter()-t
        t=time.perf_counter(); p2=g.score(short150,frames,2,device); p10=g.score(long150,frames,10,device); pilot_s=time.perf_counter()-t
        # The five-shuffle score is deterministic and independent of assessment.
        t=time.perf_counter(); perms=g.permutations(rows); sh=[]
        for repeat in range(5):
            v=np.asarray(frames).copy(); v[:,:8]=frames[np.arange(len(frames))[:,None],perms[:,repeat]]; sh.append(g.score(long3000,v,10,device))
        shuffle_s=time.perf_counter()-t; sh=np.stack(sh,1); signal=sh.mean(1).mean(1)-e10.mean(1); copy=np.repeat(np.asarray(frames)[:,9:10],10,1); copy_mse=((copy-np.asarray(frames)[:,10:])**2).mean((1,2,3,4))
        # The decision unit is one global window per seed. This matches the
        # frozen protocol and prevents a per-clip routing advantage.
        shuffle_ratio=float(unit_mean(signal,units)/max(unit_mean(copy_mse,units),1e-12))
        clean_short=float(unit_mean(p2.mean(1),units)); clean_long=float(unit_mean(p10.mean(1),units))
        # Prefix-fill replaces frames 0--7 by frame 8 and retains frames 8--9.
        t=time.perf_counter(); filled=np.asarray(frames).copy(); filled[:,:8]=filled[:,8:9]
        fill=g.score(long3000,filled,10,device); fill_s=time.perf_counter()-t; fill_signal=fill.mean(1)-e10.mean(1)
        fill_ratio=float(unit_mean(fill_signal,units)/max(unit_mean(copy_mse,units),1e-12))
        elapsed=time.perf_counter()-screen_start
        checkpoint_sha256={f"w{w}-s{s}":sha_file(Path(args.runs_root)/f"seed{seed}-w{w}"/f"checkpoint-{s:04d}.pt") for w in (2,10) for s in (150,3000)}
        decision={"seed":seed,"checkpoint_sha256":checkpoint_sha256,"shuffle_threshold":0.05,"prefix_fill_threshold":0.05,"shuffle_ratio":shuffle_ratio,"shuffle_window":10 if shuffle_ratio>=0.05 else 2,"clean_pilot_short_mse":clean_short,"clean_pilot_long_mse":clean_long,"clean_pilot_window":2 if clean_short<clean_long else 10,"prefix_fill_ratio":fill_ratio,"prefix_fill_window":10 if fill_ratio>=0.05 else 2,"same_stage_updates":150,"final_updates":3000,"selection_seconds":elapsed,"policy_timings_s":{"always_short_inference":clean_s/2,"always_long_inference":clean_s/2,"shuffle_incremental":shuffle_s,"clean_pilot_incremental":pilot_s,"prefix_fill_incremental":fill_s,"model_load_and_export_shared":max(0.0,elapsed-clean_s-pilot_s-shuffle_s-fill_s)},"wall_clock_cap_s":20.0,"wall_clock_feasible":bool(elapsed<=20.0),"policy_count":5}
        decisions.append(decision)
        for policy,window in (("always-short",2),("always-long",10),("shuffle",decision["shuffle_window"]),("clean-pilot-same-stage",decision["clean_pilot_window"]),("prefix-fill",decision["prefix_fill_window"])): result_rows.append({"seed":seed,"policy":policy,"chosen_window":int(window),"selection_seconds":elapsed,"wall_clock_cap_s":20.0,"wall_clock_feasible":bool(elapsed<=20.0)})
    motion=np.abs(np.diff(np.asarray(frames)[:,:10],axis=1)).mean(axis=(1,2,3,4)); motion_cutpoints=[float(np.quantile(motion,1/3)),float(np.quantile(motion,2/3))]
    out=Path(args.output).resolve(); need(not out.exists(),"select output exists"); out.mkdir(parents=True); (out/"selection-decisions.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in result_rows),encoding="utf-8"); freeze={"schema":"g11_freeze_v1","status":"frozen","roster_sha256":meta["roster_sha256"],"config_sha256":config_sha,"policies":["always-short","always-long","shuffle","clean-pilot-same-stage","prefix-fill"],"decisions":decisions,"motion_cutpoints":motion_cutpoints,"wall_clock_cap_s":20.0,"assessment_opened":False,"elapsed_s":time.perf_counter()-started}
    write_json(out/"freeze-manifest.json",freeze); print(json.dumps({"status":"ok","mode":"select","rows":len(result_rows),"output":str(out)},sort_keys=True))

def assess(args):
    g=g9_module(); rows,frames,meta=load_cache(args.assess_cache,"assessment"); freeze=json.loads(Path(args.freeze).read_bytes()); need(freeze.get("status")=="frozen" and freeze.get("assessment_opened") is False,"freeze status"); config_sha=freeze["config_sha256"]; device=__import__('torch').device(args.device); out=Path(args.output).resolve(); need(not out.exists(),"assess output exists"); out.mkdir(parents=True); all_rows=[]
    for seed in SEEDS:
        short=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w2",seed,2,config_sha,device,3000); long=load_bound_checkpoint(g,Path(args.runs_root)/f"seed{seed}-w10",seed,10,config_sha,device,3000); e2=g.score(short,frames,2,device); e10=g.score(long,frames,10,device); filled=np.asarray(frames).copy(); filled[:,:8]=filled[:,8:9]; ef=g.score(long,filled,10,device); fill_signal=ef.mean(1)-e10.mean(1)
        decision=next(d for d in freeze["decisions"] if d["seed"]==seed)
        choices={"always-short":2,"always-long":10,"prefix-fill":int(decision["prefix_fill_window"]),"shuffle":int(decision["shuffle_window"]),"clean-pilot-same-stage":int(decision["clean_pilot_window"])}
        motion=np.abs(np.diff(np.asarray(frames)[:,:10],axis=1)).mean(axis=(1,2,3,4)); lo,hi=freeze["motion_cutpoints"]; strata=np.where(motion<lo,"low",np.where(motion>=hi,"high","middle"))
        for policy,choice in choices.items():
            window=int(choice); mse=e10.mean(1) if window==10 else e2.mean(1); for_oracle=np.minimum(e2.mean(1),e10.mean(1));
            for i,row in enumerate(rows): all_rows.append({"seed":seed,"policy":policy,"sample_id":row["sample_id"],"action":row["unit"],"motion_stratum":str(strata[i]),"chosen_window":window,"mse":float(mse[i]),"oracle_regret":float(mse[i]-for_oracle[i]),"long_minus_short":float(e10[i].mean()-e2[i].mean())})
    fields=list(all_rows[0]);
    with (out/"assessment.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    write_json(out/"run.json",{"schema":"g11_assess_v1","status":"ok","rows":len(all_rows),"freeze_sha256":sha_file(Path(args.freeze)),"assessment_cache_sha256":meta.get("roster_sha256"),"wall_clock_cap_s":freeze.get("wall_clock_cap_s"),"motion_strata_counts":{str(k):int(sum(1 for x in strata if x==k)) for k in ("low","middle","high")},"decision_unit":"global_per_seed"}); print(json.dumps({"status":"ok","mode":"assess","rows":len(all_rows),"output":str(out)},sort_keys=True))

def smoke(args):
    # Synthetic no-model gate: deterministic policy/cost schema only.
    out=Path(args.output).resolve(); need(not out.exists(),"smoke output exists"); out.mkdir(parents=True); rows=[{"sample_id":f"a{i}","action":f"a{i}","role":"selection" if i<2 else "assessment","group":i+1} for i in range(4)]; write_json(out/"smoke.json",{"schema":"g11_smoke_v1","status":"ok","policies":["always-short","always-long","shuffle","clean-pilot-same-stage","prefix-fill"],"selection_rows":2,"assessment_rows":2,"same_stage_updates":150,"wall_clock_cap_s":20.0,"shared_cost_s":0.1,"incremental_cost_s":0.2,"motion_cutpoints":[0.1,0.2],"rows":rows}); print(json.dumps({"status":"ok","mode":"smoke","output":str(out)},sort_keys=True))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("preflight"); q.add_argument("--roster",type=Path,required=True); q.add_argument("--archive",type=Path)
    q=sub.add_parser("cache"); q.add_argument("--roster",type=Path,required=True); q.add_argument("--archive",type=Path,required=True); q.add_argument("--role",choices=("selection","assessment"),required=True); q.add_argument("--output",type=Path,required=True); q.add_argument("--ffmpeg"); q.add_argument("--library"); q.add_argument("--limit-seconds",type=float,default=3600)
    q=sub.add_parser("select"); q.add_argument("--select-cache",type=Path,required=True); q.add_argument("--runs-root",type=Path,required=True); q.add_argument("--config",type=Path); q.add_argument("--config-sha256"); q.add_argument("--output",type=Path,required=True); q.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    q=sub.add_parser("assess"); q.add_argument("--assess-cache",type=Path,required=True); q.add_argument("--runs-root",type=Path,required=True); q.add_argument("--freeze",type=Path,required=True); q.add_argument("--output",type=Path,required=True); q.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    q=sub.add_parser("smoke"); q.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); return {"preflight":preflight,"cache":cache,"select":select,"assess":assess,"smoke":smoke}[a.mode](a)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print(json.dumps({"status":"failed","error_type":type(e).__name__,"error":str(e)},sort_keys=True)); raise
