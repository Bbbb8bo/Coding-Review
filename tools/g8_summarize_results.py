"""Summarize the frozen G8 UCF101 prospective evaluation into tables and SVG."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f: return list(csv.DictReader(f))
def mean(values): return sum(values)/len(values) if values else 0.0
def f(v): return f"{float(v):.8f}"

def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--output",type=Path,required=True); args=p.parse_args()
    root=args.root; out=args.output; out.mkdir(parents=True,exist_ok=True)
    boot=read_csv(root/"bootstrap-ci.csv"); clip=read_csv(root/"evaluation-metrics-clip.csv"); step=read_csv(root/"evaluation-metrics-step.csv"); action=read_csv(root/"evaluation-metrics-action.csv"); costs=read_csv(root/"policy-costs.csv"); freeze=json.loads((root/"freeze-manifest.json").read_text(encoding="utf-8"));
    lines=["# G8 UCF101 prospective policy results", "", "This report uses the v2 decoder-eligible roster. The policy freeze was completed before the assessment cache was opened.", "", "## Frozen decisions", "", "| seed | shuffle ratio | shuffle window | clean pilot window | shuffle seconds | pilot seconds | wall-clock pilot |", "|---:|---:|---:|---:|---:|---:|:---:|"]
    for d in freeze["decisions"]: lines.append(f"| {d['seed']} | {float(d['shuffle_ratio']):.4f} | {d['shuffle_window']} | {d['clean_pilot_window']} | {float(d['shuffle_screen_s']):.3f} | {float(d['clean_pilot_screen_s']):.3f} | {d['wall_clock_feasible']} |")
    lines += ["", "## Action-bootstrap policy comparison", "", "| seed | policy | aggregate point regret | per-clip oracle regret | action mean | 95% action bootstrap interval |", "|---:|:---|---:|---:|---:|:---|"]
    for r in boot:
        lines.append(f"| {r['seed']} | {r['policy']} | {f(r['aggregate_point_regret'])} | {f(r['per_clip_oracle_regret'])} | {f(r['mean_regret'])} | [{f(r['lo'])}, {f(r['hi'])}] |")
    lines += ["", "## Policy means by frame-rate stratum", "", "| policy | fps | clips | mean MSE |", "|:---|:---|---:|---:|"]
    groups=defaultdict(list)
    for r in clip: groups[(r["policy"],r["fps"])].append(float(r["mse"]))
    for (policy,fps),vals in sorted(groups.items()): lines.append(f"| {policy} | {fps} | {len(vals)} | {f(mean(vals))} |")
    lines += ["", "## Forecast-step means", "", "| policy | step 1 | step 2 | step 5 | step 10 |", "|:---|---:|---:|---:|---:|"]
    grouped=defaultdict(list)
    for r in step: grouped[(r["policy"],int(r["forecast_step"]))].append(float(r["mse"]))
    for policy in sorted({k[0] for k in grouped}): lines.append(f"| {policy} | " + " | ".join(f(mean(grouped[(policy,s)]) ) for s in (1,2,5,10)) + " |")
    lines += ["", "## Interpretation", "", "The registered shuffle policy selected the short window for all three seeds. The clean 150-update pilot selected the long window for all three seeds. The assessment outcomes vary by seed, so the result is a prospective failure/sensitivity demonstration rather than a universal ranking of context windows. The clean pilot exceeded the shuffle screen under the registered wall-clock rule for every seed, so the wall-clock track is marked infeasible. Fixed-window and per-clip oracle regret are reported separately."]
    (out/"g8-prospective-results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    # A compact code-generated SVG for the main policy regret table.
    policies=sorted({r["policy"] for r in boot}); width,height=900,430; left,bottom=190,350; maxv=max(float(r["aggregate_point_regret"]) for r in boot) or 1.0
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;font-size:13px} .axis{stroke:#333} .bar{fill:#386cb0} .grid{stroke:#ddd}</style>','<text x="30" y="25" font-size="17">G8 UCF101 prospective aggregate point regret</text>']
    for i,policy in enumerate(policies):
        x=left+i*170; vals=[float(r["aggregate_point_regret"]) for r in boot if r["policy"]==policy]; v=mean(vals); h=260*v/maxv; svg += [f'<line class="grid" x1="{left}" y1="{bottom-h}" x2="{width-40}" y2="{bottom-h}"/>',f'<rect class="bar" x="{x}" y="{bottom-h}" width="110" height="{h}"/>',f'<text x="{x+55}" y="{bottom+20}" text-anchor="middle">{policy}</text>',f'<text x="{x+55}" y="{bottom-h-8}" text-anchor="middle">{v:.6f}</text>']
    svg += [f'<line class="axis" x1="{left}" y1="{bottom}" x2="{width-40}" y2="{bottom}"/>',f'<line class="axis" x1="{left}" y1="90" x2="{left}" y2="{bottom}"/>','</svg>']; (out/"g8-policy-regret.svg").write_text("".join(svg),encoding="utf-8")
    print(json.dumps({"status":"ok","output":str(out),"policies":policies},sort_keys=True))
if __name__=="__main__": main()
