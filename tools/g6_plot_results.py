from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--table',type=Path,required=True)
    p.add_argument('--figure',type=Path,required=True)
    a=p.parse_args()
    x=json.loads(a.summary.read_text())
    rows=[r for r in x['rows'] if r['budget']=='matched-update']
    a.csv.parent.mkdir(parents=True,exist_ok=True)
    a.csv.write_text('seed,policy,window,mse,aggregate_point_regret,per_sample_oracle_regret\n'+''.join(f"{r['seed']},{r['policy']},{r['window']},{r['mse']:.10g},{r['aggregate_point_regret']:.10g},{r['per_sample_oracle_regret']:.10g}\n" for r in rows))
    labels=['shuffle-0','shuffle-5%','clean-150','always-long']
    keys=['locked-5-shuffle-0','locked-5-shuffle-5pct','clean-150-pilot','always-long']
    seeds=[2024,2025,2026]
    lookup={(r['seed'],r['policy']):r for r in rows}
    a.table.parent.mkdir(parents=True,exist_ok=True)
    slash=chr(92)*2
    lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule','Seed & Policy & Window & MSE & Fixed regret & Per-sample regret & Wall-clock '+slash,r'\midrule']
    for s in seeds:
        for k,l in zip(keys,labels):
            r=lookup[(s,k)]
            lines.append(f"{s} & {l} & {r['window']} & {r['mse']:.4f} & {r['aggregate_point_regret']:.4f} & {r['per_sample_oracle_regret']:.4f} & -- "+slash)
    lines += [r'\bottomrule',r'\end{tabular}','']
    a.table.write_text('\n'.join(lines))
    fig,ax=plt.subplots(figsize=(6.3,3.0))
    xloc=np.arange(len(seeds)); width=.18
    for j,(k,l) in enumerate(zip(keys,labels)):
        vals=[lookup[(s,k)]['mse'] for s in seeds]
        ax.bar(xloc+(j-1.5)*width,vals,width,label=l)
    ax.set_xticks(xloc,[str(s) for s in seeds]); ax.set_ylabel('fresh Moving MNIST MSE'); ax.set_xlabel('training seed')
    ax.legend(ncol=2,frameon=False,fontsize=8); ax.grid(axis='y',alpha=.25); fig.tight_layout()
    a.figure.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.figure)
    print(json.dumps({'status':'ok','rows':len(rows),'csv':str(a.csv),'table':str(a.table),'figure':str(a.figure)},sort_keys=True))
if __name__=='__main__': main()
