"""Shape-matched calibration. Synthetic clips only. No fitted checkpoints leave memory."""
import hashlib
import io
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import torch

from temporal_review.flow_residual import FlowResidual, flow_from_history, optimizer, step, permutations
from temporal_review.public_models import state_hash, need
from temporal_review.screen_cost import feasible_prefix
from temporal_review.ucf_layout import CalibrationLayout
from temporal_review.baselines import predict_two_frame_horn_schunck


def timer():
    return time.perf_counter_ns()


def synchronize(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def fixture(count, base):
    # Independent deterministic moving square trajectories, plus fixed ramps.
    x = np.arange(64)[None,None,:]
    y = np.arange(64)[None,:,None]
    t = np.arange(20)[:,None,None]
    clip = np.empty((count,20,1,64,64),dtype=np.uint8)
    for j in range(count):
        k = j+base
        cx = 8+(k*7)%25+(t if k%2 else 19-t)
        cy = 8+(k*5)%31+(t if k%3 else 19-t)
        fg = (x-cx)**2+(y-cy)**2 <= (3+k%5)**2
        clip[j,:,0] = np.where(fg,209+k%37,(x//3+y//2+(13*k)%39))
    return clip


def batch(data, indices, w, dev, orders=None):
    frames, cache = data
    n = len(indices)
    observed = frames[indices,10-w:10].copy()
    if orders is not None:
        need(w==10 and len(orders)==n, "shuffle")
        observed[:,:8] = observed[np.arange(n)[:,None],orders]
    x = torch.from_numpy(observed).to(dev,dtype=torch.float32)/255
    off = torch.from_numpy(cache[indices]).to(dev)
    target = torch.from_numpy(frames[indices,10:].copy()).to(dev,dtype=torch.float32)/255
    return x, off, target


def short_order(n, seed, steps):
    g = np.random.Generator(np.random.PCG64(seed))
    order = np.concatenate([g.permutation(n) for _ in range(math.ceil(steps*8/n))])
    return order[:steps*8].reshape(steps,8)


def prep(frames):
    offset = flow_from_history(frames[:,:10])
    need(np.isfinite(offset).all() and offset.dtype==np.float32, "flow")
    return frames,offset


def save_state(net, opt, order, completed):
    dst=io.BytesIO()
    torch.save((net.state_dict(),opt.state_dict(),torch.from_numpy(order.copy()),completed),dst)
    return dst.getvalue()


def restore(w, seed, dev, state):
    model = FlowResidual(w,seed).to(dev)
    opt = optimizer(model)
    ms,os_,order,completed = torch.load(io.BytesIO(state),map_location="cpu",weights_only=True)
    model.load_state_dict(ms)
    opt.load_state_dict(os_)
    return model,opt,order.numpy(),completed


def same_optim(first, second):
    a,b=first.state_dict(),second.state_dict()
    need(a["param_groups"]==b["param_groups"] and a["state"].keys()==b["state"].keys(),"optimizer binding")
    for key,x in a["state"].items():
        y=b["state"][key]
        need(x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x),"optimizer history")


def integrity(data, dev):
    # A real optimizer update on synthetic inputs, with an exact continuation check.
    order=short_order(len(data[0]),2024,3000)
    ids=order[0]
    need(not np.array_equal(order[0],order[1]), "different batches")
    forward = data[1][:8]
    compare = predict_two_frame_horn_schunck(data[0][:8,8:10].astype(np.float32)/255)
    need(np.array_equal(forward,compare), "cache")
    report=[]
    for w in (2,10):
        m = FlowResidual(w,2024).to(dev)
        opt = optimizer(m)
        x,f,y = batch(data,ids,w,dev)
        need(torch.equal(m.predict(x,f), f), "initial identity")
        a = step(m,opt,x,f,y,inspect=True)
        need(a["head"]>0 and a["body"]==0, "first gradients")
        payload=save_state(m,opt,order,1)
        with torch.no_grad():
            p = m.predict(x,f)
            cpu = FlowResidual(w,2024)
            cpu.load_state_dict({k:v.detach().cpu() for k,v in m.state_dict().items()})
            ref = cpu.predict(x.cpu(),f.cpu())
            drift = float((ref-p.cpu()).abs().max())
            need(drift<=0.0001, "CPU versus device after update")
        b=step(m,opt,*batch(data,order[1],w,dev),inspect=True)
        need(b["body"]>0, "second gradients")
        twin,other,restored,pos=restore(w,2024,dev,payload)
        need(pos==1 and np.array_equal(restored,order) and np.array_equal(restored[pos],order[1]),"resume index")
        step(twin,other,*batch(data,restored[pos],w,dev))
        need(state_hash(twin)==state_hash(m), "optimizer continuation")
        same_optim(opt,other)
        report.append(dict(window=w,cache_equal=True,initial_equal=True,first=a,second=b,
                           device_drift=drift,resume_equal=True,optimizer_equal=True,
                           next_batch_equal=True,first_two_batches=order[:2].tolist(),
                           parameter_count=sum(p.numel() for p in m.parameters())))
    return report


@torch.no_grad()
def risks(model, data, dev, order=None):
    model.eval()
    n=len(data[0])
    result=[]
    for s in range(0,n,8):
        ids=np.arange(s,min(n,s+8))
        x,f,y=batch(data,ids,model.window,dev,None if order is None else order[ids])
        loss=(model.predict(x,f)-y).square().mean((1,2,3,4))
        result.append(loss.detach().cpu().numpy().astype(np.float64))
    out=np.concatenate(result)
    need(out.shape==(n,) and np.isfinite(out).all(), "incomplete forward")
    return out


def mean_by_class(a, nclass):
    if isinstance(nclass, CalibrationLayout):
        return nclass.selection_mean(a)
    need(a.ndim==1 and len(a)%nclass==0, "class size")
    return float(a.reshape(nclass,-1).mean(1).mean())


def prepare_long(train, select, dev, classes):
    model=FlowResidual(10,2024).to(dev)
    opt=optimizer(model)
    for i in range(2):
        step(model,opt,*batch(train,np.arange(8)+i*8,10,dev))
    # Only stand-ins for an already available curve and an already selected long state.
    val=mean_by_class(risks(model,select,dev),classes)
    curve=json.dumps([val]*21).encode()
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    obs=select[0][:,9:10].astype(np.float32)/255
    y=select[0][:,10:].astype(np.float32)/255
    copy=mean_by_class(((obs-y)**2).mean((1,2,3,4),dtype=np.float64),classes)
    return curve,state,copy


def run_probe(archive, select, dev, classes, recompute=False):
    curve,state,c=archive
    synchronize(dev)
    t=timer()
    best=min(json.loads(curve))
    m=FlowResidual(10,2024)
    m.load_state_dict(state)
    m.to(dev)
    if recompute:
        best=mean_by_class(risks(m,select,dev),classes)
    orders=np.array([permutations(f"fixture/{i:04}","main",5) for i in range(len(select[0]))])
    vals=np.stack([risks(m,select,dev,orders[:,j,:]) for j in range(5)])
    score=mean_by_class(vals.mean(0),classes)-best
    choose=score>0.05*c
    synchronize(dev)
    elapsed=timer()-t
    need(type(choose) is bool and elapsed>0, "probe")
    return elapsed


def train_interval(train, select, dev, classes, archive, state, seed, start, end):
    synchronize(dev)
    t=timer()
    curve,_,copy=archive
    long_best=min(json.loads(curve)[:end//150+1])
    if state is None:
        model=FlowResidual(2,seed).to(dev)
        opt=optimizer(model)
        best=mean_by_class(risks(model,select,dev),classes)
        order=short_order(len(train[0]),seed,3000)
        saved=[]
    else:
        model,opt,best,order,saved=state
    for k in range(start,end):
        step(model,opt,*batch(train,order[k],2,dev))
    now=mean_by_class(risks(model,select,dev),classes)
    best=min(best,now)
    saved.append(save_state(model,opt,order,end))
    choose=(best-long_best)>0.05*copy
    synchronize(dev)
    elapsed=timer()-t
    need(type(choose) is bool and elapsed>0 and saved[-1], "prefix")
    return elapsed,(model,opt,best,order,saved)


def timing(train, select, dev, classes, archive, *, small=False):
    stride=2 if small else 150
    states=[None]*3
    totals=[0]*3
    paths=[]
    primary=[0]*3
    for end in range(stride, (stride if small else 3000)+1, stride):
        for j in range(3):
            if end==stride and j!=1:
                primary[j]=run_probe(archive,select,dev,classes)
            ns,states[j]=train_interval(train,select,dev,classes,archive,states[j],
                                         2024,end-stride,end)
            totals[j]+=ns
            if end==stride and j==1:
                primary[j]=run_probe(archive,select,dev,classes)
        q=int(statistics.median(primary))
        med=int(statistics.median(totals))
        paths.append(dict(step=end,ns=totals.copy(),median=med))
        if med>q:
            break
    extra=[run_probe(archive,select,dev,classes,True) for _ in range(3)]
    info=dict(probe_ns=primary,full_six_ns=extra,Q_ns=q,paths=paths,
              first_step=stride,sequence=["Q-short","short-Q","Q-short"])
    if not small:
        entries=[(r["step"],r["median"]) for r in paths]
        alt=max(q,entries[0][1])
        info.update(prefix=feasible_prefix(q,entries),alternative_ns=alt,
                    alternative_prefix=feasible_prefix(alt,entries))
    return info


def layout_evidence(layout):
    raw = json.dumps(layout.payload(), sort_keys=True, separators=(",", ":")).encode()
    size = layout.sizes[1]
    return dict(counts_sha256=hashlib.sha256(raw).hexdigest(),
                selection_batches=(size+7)//8, last_size=(size-1)%8+1,
                aggregation="group_then_action", actions=len(layout.selection_counts))


def run(dev, layout=None):
    need(dev in ("cpu","cuda"),"mode")
    torch.set_num_threads(1)
    torch.manual_seed(2024)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    check=dev=="cpu"
    if layout is None:
        classes=3 if check else 101
        ntrain,nselect=(16,9) if check else (1414,303)
    else:
        need(isinstance(layout, CalibrationLayout), "count layout")
        classes=layout
        ntrain,nselect=layout.sizes
    env=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
             runtime=torch.version.cuda,mode=dev)
    if not check:
        name=torch.cuda.get_device_name(0)
        need(sys.platform=="linux" and sys.version_info[:2]==(3,12) and
             torch.__version__.split("+")[0]=="2.8.0" and torch.version.cuda=="12.8" and
             name.replace(" ","")=="NVIDIAGeForceRTX4090D" and torch.cuda.device_count()==1, "platform")
        env.update(device=name,cudnn=torch.backends.cudnn.version())
        torch.cuda.reset_peak_memory_stats()
    source=time.monotonic()
    train=prep(fixture(ntrain,0))
    select=prep(fixture(nselect,5000))
    prep_s=time.monotonic()-source
    print(f"Fixture generated, preparation {prep_s:.3f}s",flush=True)
    checks=integrity(train,dev)
    previous=prepare_long(train,select,dev,classes)
    # Discard one complete probe and one small training interval to warm up both code paths.
    run_probe(previous,select,dev,classes)
    train_interval(train,select,dev,classes,previous,None,2024,0,2)
    if not check:
        torch.cuda.reset_peak_memory_stats()
    info=timing(train,select,dev,classes,previous,small=check)
    return dict(kind="artificial_cpu_smoke" if check else "artificial_cuda_calibration",
        real_samples=0,checkpoint_files=0,fixture_counts=[ntrain,nselect],env=env,
        prep_seconds=prep_s,checks=checks,timing=info,
        **({} if layout is None else {"layout": layout_evidence(layout)}),
        peak_allocated_bytes=0 if check else torch.cuda.max_memory_allocated())


def main(layout_payload=None):
    need(len(sys.argv)==2 and sys.argv[1] in ("--cpu-smoke","--cuda-calibrate"),"explicit mode")
    gpu=sys.argv[1]=="--cuda-calibrate"
    if gpu:
        need(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","determinism")
    layout = None if layout_payload is None else CalibrationLayout.load(layout_payload)
    result=run("cuda" if gpu else "cpu",layout)
    print("PAYLOAD "+json.dumps(result,allow_nan=False,sort_keys=True),flush=True)


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[2]=="--layout":
        payload=json.loads(Path(sys.argv[3]).read_bytes())
        del sys.argv[2:]
        need(type(payload) is dict, "layout")
        main(payload)
    else:
        main()
