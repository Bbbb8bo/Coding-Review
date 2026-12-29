"""Decoder-only eligibility screen used before freezing a replacement UCF roster.

This tool records no model scores and writes no frames. It may inspect candidate
AVI members to establish the strict 20-frame, 64x64, finite-frame contract.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from pathlib import Path
from temporal_review import ucf_engineering as eng

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def need(ok, field):
    if not ok: raise ValueError(field)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--archive",type=Path,required=True); p.add_argument("--inventory",type=Path,required=True); p.add_argument("--prior",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--max-per-action",type=int,default=6); p.add_argument("--limit-seconds",type=float,default=1800); args=p.parse_args()
    archive=args.archive.resolve(strict=True); prior=set(x.strip() for x in args.prior.read_text(encoding="utf-8").splitlines() if x.strip())
    candidates=[]
    for row in csv.DictReader(args.inventory.open(encoding="utf-8",newline="")):
        if row["directory"]!="False" or row["name"] in prior: continue
        candidates.append(row)
    candidates.sort(key=lambda r:(r["action"],int(r["group"]),r["name"]))
    selected=[]; tested=[]; counts={}; begin=time.monotonic(); deadline=begin+args.limit_seconds
    lib=eng.resolve_archive_library(None); ff=eng.resolve_ffmpeg(None)
    with archive.open("rb",buffering=0) as stream:
        for row in candidates:
            if counts.get(row["action"],0)>=3: continue
            if time.monotonic()>=deadline: break
            if sum(counts.values())>=101*3: break
            item=eng.Member(row["name"],int(row["offset"]),int(row["header_size"]),int(row["packed"]),int(row["unpacked"]),row["stored_crc32"].lower(),int(row["method"]))
            rec={"name":row["name"],"action":row["action"],"group":int(row["group"]),"status":"failed"}
            try:
                avi=eng.extract(stream,item,frozenset({item}),archive.stat().st_size,lib,deadline)
                try:
                    hist,future,seal=eng.process(avi,ff,deadline)
                    need(hist.shape==(10,1,64,64) and future.shape==(10,1,64,64),"shape")
                    rec.update({"status":"ok","fps":f"{seal['rate']}/{seal['scale']}","lo":int(seal["lo"]),"avi_sha256":seal["avi_sha"],"clip_sha256_uint8":seal["clip_sha"]})
                    selected.append({"name":row["name"],"action":row["action"],"group":int(row["group"]),"fps":f"{seal['rate']}/{seal['scale']}","lo":int(seal["lo"]),"member":{"offset":int(row["offset"]),"header_size":int(row["header_size"]),"packed":int(row["packed"]),"unpacked":int(row["unpacked"]),"method":int(row["method"]),"crc":row["stored_crc32"].lower()}})
                    counts[row["action"]]=counts.get(row["action"],0)+1
                finally: del avi
            except Exception as exc: rec["error_type"]=type(exc).__name__; rec["error"]=str(exc)
            tested.append(rec)
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    need(len(selected)==303,"eligible count")
    selected.sort(key=lambda r:(r["action"],r["name"]))
    for i,row in enumerate(selected): row.update({"dataset":"UCF101","role":"untouched_assess_v2","position":i,"sample_id":row["name"],"unit":row["action"]})
    roster={"schema":"g8_ucf101_untouched_roster_v2","dataset":"UCF101","archive_bytes":archive.stat().st_size,"archive_sha256":sha(archive),"selection_rule":"first three decoder-eligible clips per action after excluding prior accessed names; decoder-only screen before freeze","rows":selected,"action_counts":{a:3 for a in sorted(counts)}}
    raw=json.dumps(roster,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()+b"\n"; (out/"roster.json").write_bytes(raw); (out/"screen.json").write_text(json.dumps({"schema":"g8_ucf_roster_screen_v1","status":"ok","tested":len(tested),"selected":len(selected),"tested_rows":tested,"archive_sha256":sha(archive)},sort_keys=True,separators=(",",":"))+"\n",encoding="utf-8"); print(json.dumps({"status":"ok","tested":len(tested),"selected":len(selected),"output":str(out)},sort_keys=True))
if __name__=="__main__": main()
