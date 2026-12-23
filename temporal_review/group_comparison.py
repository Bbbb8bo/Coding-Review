"""Numerical checks for paired video groups. No data loaders or training.

All three seeds must refer to the same group rows. The caller supplies a
frozen list of action/group keys, not one row per training seed. Results are
conditional stability diagnostics, with no guarantee of population coverage.
"""
import math
import numpy as np


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _risks(values, shape):
    x = np.asarray(values)
    _check(x.dtype.kind == "f" and x.shape == shape and np.isfinite(x).all()
           and x.min() >= 0 and x.max() <= 1, "risk array")
    return x.astype(np.float64, copy=False)


def _groups(ids, classes):
    _check(isinstance(classes,(list,tuple)) and len(classes)>=2
           and all(type(x) is str and x for x in classes)
           and len(set(classes))==len(classes), "expected classes")
    _check(all(isinstance(key,tuple) and len(key)==2 and type(key[0]) is str
               and type(key[1]) is int and 1<=key[1]<=25 for key in ids), "group keys")
    _check(len(set(ids))==len(ids) and set(x for x,_ in ids)==set(classes), "coverage")
    rows = {a:[] for a in classes}
    for i,(action,g) in enumerate(ids):
        rows[action].append((g,i))
    return [[i for g,i in sorted(rows[a])] for a in sorted(classes)]


def decision_terms(shuffle, direct, gain, copy, margin=0.05):
    """One frozen pair. Differences are in MSE units. No evaluation surcharge."""
    _check(all(type(x) in (int,float) and math.isfinite(x) for x in
               (shuffle,direct,gain,copy,margin)), "scalar")
    _check(0<=copy<=1 and 0<=margin<=1 and
           all(-1<=x<=1 for x in (shuffle,direct,gain)), "MSE scale")
    a0 = int(direct>0)
    ag = int(direct>margin*copy)
    a = int(shuffle>margin*copy)
    base = max(0,gain)-a0*gain
    threshold = (a0-ag)*gain
    proxy = (ag-a)*gain
    loss = max(0,gain)-a*gain
    return dict(zero=a0,clean=ag,probe=a,zero_loss=base,margin_delta=threshold,
                proxy_delta=proxy,loss=loss,miss=(a==0 and ag==1 and gain>0))


def selection(ids, classes, copy, short, long, draws):
    """Consume selection MSEs. Draws are per-permutation errors, never predictions."""
    idx = _groups(ids,classes)
    n = len(ids)
    def agg(x):
        return np.mean([x[subset].mean(0) for subset in idx],0)
    c = float(agg(_risks(copy,(n,))))
    s = agg(_risks(short,(n,3)))
    l = agg(_risks(long,(n,3)))
    p = agg(_risks(draws,(n,3,5)).mean(-1))
    return dict(copy=c,shuffle=(p-l).tolist(),direct=(s-l).tolist(),
                a_shuffle=((p-l)>0.05*c).astype(int).tolist(),
                a_direct=((s-l)>0.05*c).astype(int).tolist())


def stability(ids, classes, flow, short, long):
    """Paired, class-stratified resampling with shared indices across seeds.

    The inputs must be in the same row order. Flow has shape (groups,),
    short and long have shape (groups, 3), with seeds 2024, 2025, 2026.
    """
    subsets = _groups(ids,classes)
    n = len(ids)
    f = _risks(flow,(n,))[:,None]
    s = _risks(short,(n,3))
    l = _risks(long,(n,3))
    contrasts = np.stack((f-s, f-l, s-l),axis=-1)
    means = np.stack([contrasts[k].mean(0) for k in subsets])
    point = means.mean(0)
    per_class = means.mean(1)
    omit = (per_class.sum(0)-per_class)/(len(classes)-1)
    sizes = [len(k) for k in subsets]
    out = dict(order=["flow_minus_short","flow_minus_long","short_minus_long"],
               n_groups=n,group_counts=dict(zip(sorted(classes),sizes)),seeds=[2024,2025,2026],
               by_seed=point.tolist(),mean=point.mean(0).tolist(),
               min_seed=point.min(0).tolist(),max_seed=point.max(0).tolist(),
               omit_range=[omit.min(0).tolist(),omit.max(0).tolist()],
               resampled=False,stable_positive=None)
    if min(sizes)<2:
        return out
    # The mean is linear. Average the three matched seeds before resampling
    # to share exactly the same draws among all windows, seeds and methods.
    random = np.random.Generator(np.random.PCG64(4612026))
    basic = np.zeros((20000,3),dtype=np.float64)
    adjusted = np.zeros_like(basic)
    for k,mu in zip(subsets,per_class):
        m = len(k)
        row_means = contrasts[k].mean(1)
        samples = random.integers(0,m,size=(20000,m))
        boot = row_means[samples].mean(1)
        basic += boot
        adjusted += mu+(boot-mu)*math.sqrt(m/(m-1))
    low,low_adj = [np.quantile(a/len(classes),0.05/3,axis=0,method="linear")
                   for a in (basic,adjusted)]
    out.update(resampled=True,replicates=len(basic),rng_seed=4612026,
               lower=low.tolist(),scaled_lower=low_adj.tolist(),
               stable_positive=bool((point>0).all() and (low>0).all() and (low_adj>0).all()))
    return out
