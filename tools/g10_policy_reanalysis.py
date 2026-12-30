from __future__ import annotations
import argparse, csv, json, math, random
from pathlib import Path
from collections import defaultdict

THRESHOLDS = [0.0, 0.02, 0.05, 0.10]
B = 20000

def read_csv(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def pct(vals, p):
    vals = sorted(vals)
    if not vals: return float('nan')
    x = (len(vals)-1)*p
    lo = math.floor(x); hi = math.ceil(x)
    if lo == hi: return vals[lo]
    return vals[lo] + (vals[hi]-vals[lo])*(x-lo)

def boot_delta(short, long, seed):
    keys = sorted(set(short) & set(long))
    diffs = [long[k]-short[k] for k in keys]
    rng = random.Random(seed)
    samples=[]
    for _ in range(B):
        samples.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)/len(diffs))
    return sum(diffs)/len(diffs), pct(samples,.025), pct(samples,.975), len(keys)

def family_inputs(root: Path, family: str):
    if family == 'original':
        # The released G9 paper keeps the original prospective evaluation
        # under the acceptance evidence directory, while the source archive
        # contains the capacity follow-up and reanalysis.
        base = root / 'evidence'
        actions = base / 'evaluation-metrics-action.csv'
        freeze = base / 'freeze-manifest.json'
        costs = base / 'policy-costs.csv'
    else:
        # The capacity follow-up is supplied as a repository-relative evidence root.
        base = root
        actions = base / 'evaluation-metrics-action.csv'
        freeze = base / 'freeze' / 'freeze-manifest.json'
        costs = base / 'policy-costs.csv'
    return actions, freeze, costs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--g9-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    all_threshold=[]; all_ci=[]; all_cost=[]; reports=[]
    for family in ('original','capacity'):
        actions_path, freeze_path, costs_path = family_inputs(args.g9_root, family)
        action_rows=read_csv(actions_path)
        freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
        # Action-balanced final risk by seed and window. Use always controls only.
        risk=defaultdict(lambda: defaultdict(dict))
        for r in action_rows:
            seed=int(r['seed']); policy=r['policy']; action=r['action']; mse=float(r['mse'])
            risk[seed][policy][action]=mse
        seeds=sorted(risk)
        short_by_seed={}; long_by_seed={}
        for s in seeds:
            short_by_seed[s]={a:v for a,v in risk[s]['always-short'].items()}
            long_by_seed[s]={a:v for a,v in risk[s]['always-long'].items()}
            delta,lo,hi,n=boot_delta(short_by_seed[s],long_by_seed[s], 20261229 + s + (0 if family=='original' else 1000))
            all_ci.append({'family':family,'seed':s,'short_mse':f'{sum(short_by_seed[s].values())/n:.12g}','long_mse':f'{sum(long_by_seed[s].values())/n:.12g}','signed_long_minus_short':f'{delta:.12g}','ci_lo':f'{lo:.12g}','ci_hi':f'{hi:.12g}','bootstrap_unit':'action','bootstrap_replicates':str(B),'n_actions':str(n)})
        decisions={int(d['seed']):d for d in freeze['decisions']}
        for s in seeds:
            short_mean=sum(short_by_seed[s].values())/len(short_by_seed[s]); long_mean=sum(long_by_seed[s].values())/len(long_by_seed[s]); best=min(short_mean,long_mean)
            d=decisions[s]
            for t in THRESHOLDS:
                action='long' if float(d['shuffle_ratio']) > t else 'short'
                selected=long_mean if action=='long' else short_mean
                all_threshold.append({'family':family,'seed':s,'threshold':f'{t:.4f}','shuffle_ratio':f"{float(d['shuffle_ratio']):.12g}",'S_sel_over_C':f"{float(d['shuffle_ratio']):.12g}",'G_sel_over_C':f"{(float(d['clean_pilot_short_mse'])-float(d['clean_pilot_long_mse']))/float(d['copy_mse']):.12g}",'action':action,'assessment_mse':f'{selected:.12g}','fixed_window_regret':f'{selected-best:.12g}','short_assessment_mse':f'{short_mean:.12g}','long_assessment_mse':f'{long_mean:.12g}','selection_screen_s':f"{float(d['shuffle_screen_s']):.12g}",'clean_pilot_s':f"{float(d['clean_pilot_screen_s']):.12g}",'pilot_updates':str(d['pilot_updates'])})
        if costs_path.exists():
            for r in read_csv(costs_path):
                r={'family':family, **r}; all_cost.append(r)
        reports.append({'family':family,'seeds':seeds,'thresholds':THRESHOLDS,'assessment_unit':'action-balanced mean over 101 actions','bootstrap_unit':'action','bootstrap_replicates':B})
    fields=['family','seed','threshold','shuffle_ratio','S_sel_over_C','G_sel_over_C','action','assessment_mse','fixed_window_regret','short_assessment_mse','long_assessment_mse','selection_screen_s','clean_pilot_s','pilot_updates']
    write_csv(args.out/'g10-threshold-scan.csv',all_threshold,fields)
    write_csv(args.out/'g10-signed-contrast-ci.csv',all_ci,['family','seed','short_mse','long_mse','signed_long_minus_short','ci_lo','ci_hi','bootstrap_unit','bootstrap_replicates','n_actions'])
    if all_cost:
        cfields=['family']+list(all_cost[0].keys())[1:]
        write_csv(args.out/'g10-cost-summary.csv',all_cost,cfields)
    (args.out/'g10-analysis-manifest.json').write_text(json.dumps({'schema':'g10_policy_reanalysis_v1','inputs':reports,'thresholds':THRESHOLDS,'bootstrap_replicates':B,'source':'frozen G9 action CSV and freeze manifests','results':['g10-threshold-scan.csv','g10-signed-contrast-ci.csv','g10-cost-summary.csv']},indent=2),encoding='utf-8')
    with (args.out/'G10-local-reanalysis.md').open('w',encoding='utf-8') as f:
        f.write('# G10 local reanalysis\n\n')
        f.write('This report uses frozen G9 action-level assessment CSVs and freeze manifests. It does not train, decode, open test data, or alter any checkpoint. Assessment MSE is the action-balanced mean over the 101 UCF101 actions. Signed intervals are paired action bootstrap intervals for long minus short.\n\n')
        f.write('The threshold grid is 0%, 2%, 5%, and 10%. The shuffle policy chooses long when the recorded shuffle ratio is strictly above the threshold. The assessment objective remains the same unpriced action-balanced MSE at every threshold.\n\n')
        f.write('Cost limitation: the tables retain measured screen and final-fit subroutine times. They do not invent end-to-end from-scratch timing. The existing clean-150 pilot is marked infeasible for the registered matched-wall-clock screen.\n')
    print(json.dumps({'status':'ok','out':str(args.out),'threshold_rows':len(all_threshold),'ci_rows':len(all_ci),'cost_rows':len(all_cost),'bootstrap_replicates':B},sort_keys=True))
if __name__=='__main__': main()
