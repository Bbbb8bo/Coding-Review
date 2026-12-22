"""Render the tabular comparison, policy and appendix fragments from numerical logs.

Use python -I -B tools/render_window_tables.py --replay runs/reproduction --out runs/tables
after replay_heldout.py. Only the published aggregates and development logs are read.
"""
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Use standard Python without -O to retain numerical checks.")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--replay", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
F = args.replay
out = args.out
if out.exists():
    parser.error("select a new output directory")
tools = Path(__file__).resolve().parent
def h(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()

def write(name,content):
    with (out/name).open("xb") as stream:
        stream.write(content.encode("utf8"))

def dev(name):
    result = subprocess.run([sys.executable, "-I", "-B", str(tools/name)],
                            check=True, capture_output=True, cwd=tools.parent)
    records = list(csv.DictReader(io.StringIO(result.stdout.decode("utf-8-sig"))))
    mapping = {(r["group"],r["seed"]):r for r in records}
    assert len(records)==len(mapping)==12
    return mapping

manifest=json.loads((F/'replay.json').read_bytes())
def get(x):
    with x.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
for k in ('primary','seeds','effects','costs','metrics','KTH'):
    assert h(F/(k+'.csv'))==manifest['tables'][k]['sha256']
def key(r):return (r['dataset'],r['model'],r['seed'])
def index(rows):
    a={key(r):{n:float(t) for n,t in r.items() if n not in ('dataset','model','seed')} for r in rows}
    assert len(a)==len(rows)==12
    return a
a=index(get(F/'primary.csv'))
s={(r['dataset'],r['model'],r['quantity']):[float(r[i]) for i in ('mean','sample_sd')] for r in get(F/'seeds.csv')}
labels={'KTH':'KTH','MovingMNIST':'Moving MNIST'}
def build(rows):
    controls={}
    data1=[]
    data2=[]
    for d in labels:
        pairs={tuple(rows[k][n] for n in ('copy','flow')) for k in rows if k[0]==d}
        assert len(pairs)==1
        controls[d]=[f'{x*1000:.3f}' for x in next(iter(pairs))]
        for model in ('ConvLSTM','SimVP-Lite'):
            group=[rows[d,model,str(seed)] for seed in (2024,2025,2026)]
            row=['KTH' if d=='KTH' else 'MM',model]
            for n in ('E2','E10','Ep','S','G','D'):
                rel=n in ('S','G','D')
                items=[r[n]/r['E2'] if rel else r[n] for r in group]
                v=[mean(items),stdev(items)]
                check=s[d,model,n+('_over_E2' if rel else '')]
                assert max(abs(i-j) for i,j in zip(v,check))<1e-12
                row.append([f'{x*100:.2f}' if rel else f'{x*1000:.3f}' for x in v])
            data1.append(row)
            for seed,r in zip((2024,2025,2026),group):
                w='10' if r['select_S']>0.05*r['select_C'] else '2'
                assert int(w)==r['window'] and abs(r['global']-r['E'+w])<=1e-12
                assert abs(r['D']-(r['Ep']-r['E2']))<=1e-12
                best=min(r['E2'],r['E10'])
                x=r['global']-best
                assert abs(r['global_excess']-x)<=1e-12 and abs(r['motion_excess']-r['motion']+best)<=1e-12
                assert abs(100*x/r['select_C']-r['global_excess_pct_C'])<=1e-10
                band=[r['global_excess_pct_C'+tail] for tail in ('','_lo','_hi')]
                data2.append(row[:2]+[str(seed),w]+[f'{1000*r[n]:.3f}' for n in ('E2','E10','global','motion')]+[f'{1000*x:.3f}',f'{band[0]:.2f} [{band[1]:.2f}, {band[2]:.2f}]'])
    return dict(controls=controls,diagnosis=data1,policy=data2)
display=build(a)

select=dev("replay_multiseed.py")
assess=dev("replay_independent.py")
assert set(select)==set(assess)
fac={"ConvLSTM":"convlstm","SimVP-Lite":"simvp_lite_v1"}
def table(name,caption,spec,header,lines):
    tex=[r"\begin{table*}[t]",r"\centering\small",r"\caption{"+caption+"}",
         r"\label{tab:"+name+"}",r"\begin{tabular}{@{}"+spec+r"@{}}",
         r"\toprule",header+r" \\",r"\midrule"]
    for line in lines:
        assert len(line)==len(spec)
        tex.append(" & ".join(line)+r" \\")
    tex.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    return name+".tex","\n".join(tex)

def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-10),(x,y)

paths=[]
cutoffs=[]
for (ds,model,seed),r in sorted(a.items()):
    k=(ds+"/"+fac[model],seed)
    d,e=select[k],assess[k]
    assert d["cap"]=="3000" and d["role"]=="best"
    for flag in ["short","long"]:
        j="2" if flag=="short" else "10"
        close(d[flag+"_step"],r[flag+"_step"])
        close(e["step"+j],r[flag+"_step"])
    close(r["select_C"],d["copy"])
    close(r["select_S"],d["S"])
    close(e["shuffle_window"],r["window"])
    close(float(e["short_mse"])-float(e["long_mse"]),e["G"])
    C=r["select_C"]
    if model=="SimVP-Lite":
        cutoffs.append((r["select_S"]/C,r["G"]/r["E2"]))
    paths.append(["MM" if ds=="MovingMNIST" else ds,model,seed,d["short_step"],d["long_step"],
                  str(int(r["window"]))]+[f"{x:.2f}" for x in [
                      100*r["select_S"]/C,100*float(d["G"])/C,100*float(e["G"])/C,
                      100*r["G"]/C,r["G_pct_E2"],r["G_pct_E2_lo"],r["G_pct_E2_hi"]]])
cutoffs.sort()
assert len(set(x for x,g in cutoffs))==6
summary=[]
for j in range(7):
    losses=[max(0,g if i<j else -g) for i,(score,g) in enumerate(cutoffs)]
    summary.append([j,sum(x>0 for x in losses),100*mean(losses)])
grid=[]
for pct in range(11):
    v=[]
    for seed in ("2024","2025","2026"):
        r=a["KTH","SimVP-Lite",seed]
        C=r["select_C"]
        val=float(assess["KTH/simvp_lite_v1",seed]["G"])
        cost=C*pct/100
        long=r["select_S"]>cost
        v.extend(100*max(0,cost-g if long else g-cost)/C for g in (val,r["G"]))
        matches=[q for q in get(F/"costs.csv") if (q["dataset"],q["model"],q["seed"],int(q["percent"]))==
                 ("KTH","SimVP-Lite",seed,pct)]
        assert len(matches)==1
        close(matches[0]["window"],10 if long else 2)
        close(float(matches[0]["global_excess"])*100/C,v[-1])
    grid.append([str(pct)]+[f"{x:.2f}" for x in v[::2]+v[1::2]])
mets=get(F/"metrics.csv")
ms={(r["dataset"],r["model"],r["seed"],r["method"],r["metric"]):r for r in mets}
assert len(ms)==len(mets)
metrics=[]
for ds in labels:
    for family,method in [(None,"copy"),(None,"flow")]+[(m,x) for m in fac for x in ("short","long")]:
        vals=[]
        for measure,at in (("mse","h1"),("mse","h5"),("mse","h10"),("mse","all"),("mae","all"),("ssim","all")):
            if family is None:
                vec=[float(ms[ds,"reference","",method,measure][at])]
                if measure=="mse" and at=="all":
                    close(vec[0],a[ds,"ConvLSTM","2024"][method])
            else:
                vec=[float(ms[ds,family,str(seed),method,measure][at]) for seed in (2024,2025,2026)]
            vals.append(f"{mean(vec):.4f}" if measure=="ssim" else f"{1000*mean(vec):.3f}")
        metrics.append(["MM" if ds=="MovingMNIST" else ds,
                        (family+" "+("2" if method=="short" else "10")) if family else method.title()]+vals)

supplements=[
    table("transfer",r"From selection to test. Each row uses the same two checkpoint steps and one frozen window $w$. Damage and gains in the middle four columns are percentages of selection copy MSE $C$. The last three columns use test short risk as denominator and give the point estimate and paired 95\% interval endpoints conditional on the fits. Dev is the independent development split. MM denotes Moving MNIST.",
          "llrrrrrrrrrrr",r"Data & Model & Seed & Step 2 & Step 10 & $w$ & $S_{\rm sel}$ & $G_{\rm sel}$ & $G_{\rm dev}$ & $G_{\rm test}$ & $100G/E_2$ & Low & High",paths),
    table("charges",r"KTH SimVP-Lite. Excess risk as a percentage of $C$, with the same charge applied to the threshold and every long prediction. The two blocks report seeds 2024, 2025 and 2026. This grid includes a zero-threshold rule at zero charge. The primary unpriced evaluation in Table~\ref{tab:heldout-policy} retains its fixed $5\%$ threshold.",
          "rrrrrrr",r"$100c/C$ & Dev 24 & Dev 25 & Dev 26 & Test 24 & Test 25 & Test 26",grid),
    table("metrics",r"Test errors for clean predictors. MSE at steps 1, 5, 10 and across all ten forecasts, then full-horizon MAE and SSIM. Errors are multiplied by $10^3$. Higher SSIM is better. Neural rows average the three seed estimates, whereas each deterministic control is counted once.",
          "llrrrrrr",r"Data & Predictor & MSE 1 & MSE 5 & MSE 10 & MSE all & MAE & SSIM",metrics)]
actions=[]
action_records=[x for x in get(F/"KTH.csv") if x["group"]=="actions"]
assert len(action_records)==36
for code in ("boxing","handclapping","handwaving","jogging","running","walking"):
    line=[code]
    for family in fac:
        for seed in ("2024","2025","2026"):
            record,=[x for x in action_records if (x["model"],x["seed"],x["code"])==(family,seed,code)]
            close(record["G"],float(record["E2"])-float(record["E10"]))
            line.append(f'{100*float(record["G"])/float(record["E2"]):.2f}')
    actions.append(line)
supplements.append(table("actions",r"KTH test gain $100G/E_2$ within each action. The first three columns are ConvLSTM seeds 2024--2026 and the next three are SimVP-Lite in the same order. Each row uses its own short risk.", "lrrrrrr",r"Action & Conv 24 & Conv 25 & Conv 26 & Lite 24 & Lite 25 & Lite 26",actions))
out.mkdir(parents=True)
for fname,contents in supplements:
    write(fname,contents)
write("cutoffs.json",json.dumps(summary,indent=2)+"\n")
print("post hoc partitions, wrong choices and mean excess (% of short risk)",summary)

m=display['controls']
tab1 = r"""% Requires booktabs and graphicx. Computed from the held-out numeric replay.
\begin{table*}[t]
\centering
\caption{Does shuffle damage track the gain from retraining? $E_2$, $E_{10}$ and $E_p$ are clean short, clean long and shuffled long MSE ($\times 10^3$). For each seed, divide $S=E_p-E_{10}$, $G=E_2-E_{10}$ and $D=S-G$ by $E_2$ and express as percentages. Values show the mean and sample standard deviation across three training seeds. MM denotes Moving MNIST.}
\label{tab:heldout-diagnostic}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Data & Model & $E_2$ & $E_{10}$ & $E_p$ & $100 S/E_2$ & $100 G/E_2$ & $100 D/E_2$ \\
\midrule
"""
for i,r in enumerate(display['diagnosis']):
    if i==2:tab1+=r"\midrule"+'\n'
    tab1+=' & '.join(r[:2]+['$'+x+r' \pm '+y+'$' for x,y in r[2:]])+r' \\'+'\n'
tab1+=r"""\bottomrule
\end{tabular}}
\par\smallskip
\begin{minipage}{\textwidth}\footnotesize
The deterministic last-frame and Horn--Schunck baselines obtain """+m["KTH"][0]+" and "+m["KTH"][1]+" on KTH and "+m["MovingMNIST"][0]+" and "+m["MovingMNIST"][1]+r""" on MM, respectively, on the same MSE scale. Each KTH person and each MM video receives equal weight within its benchmark.
\end{minipage}
\end{table*}
"""
tab2=r"""% Requires booktabs and graphicx.
\begin{table*}[t]
\centering
\caption{Consequences of frozen window choices. The rule selects ten frames only when selection shuffle damage exceeds 5\% of selection copy MSE $C$. The motion policy selects ten frames when the last two frames differ more than the training median. $R$ is the rule's test MSE minus the lower of the two fixed-window test MSEs. The four risks and $R$ use MSE $\times 10^3$ with no cost penalty. The final column gives the excess as a percentage of $C$ with a paired 95\% interval.}
\label{tab:heldout-policy}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
Data & Model & Seed & Choice & Fixed 2 & Fixed 10 & Rule & Motion & $R$ & $100 R/C$ [95\% interval] \\
\midrule
"""
for i,r in enumerate(display['policy']):
    if i and i%3==0:tab2+=r"\midrule"+'\n'
    tab2+=' & '.join((r[:2] if i%3==0 else ['',''])+r[2:])+r' \\'+'\n'
tab2+=r"""\bottomrule
\end{tabular}}
\par\smallskip
\begin{minipage}{\textwidth}\footnotesize
MM denotes Moving MNIST. We resample nine KTH people or 10,000 MM videos in 2,000 paired bootstrap draws within each trained seed. Each draw recomputes the better fixed comparator. We hold $C$ and the decisions fixed. Intervals use the 2.5th and 97.5th percentiles.
\end{minipage}
\end{table*}
"""
write("heldout-diagnostic.tex",tab1)
write("heldout-policy.tex",tab2)
for n in ('heldout-diagnostic.tex','heldout-policy.tex'):
    t=(out/n).read_text('utf8')
    assert t.count('{')==t.count('}')
    assert t.count('$')%2==0
    assert len([s for s in t.splitlines() if s.endswith(r'\\')])==(5 if 'diagnostic' in n else 13)
    print(n,h(out/n))
