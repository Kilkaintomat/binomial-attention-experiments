"""Fixed samples, single-GPU prefill, no generation. Persist only complete measurements."""
import json, math, statistics as st, time, gc, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from model import grid
from parity import checks
from diagnostics import diagnostic, write

SHAPES=((1,1024),(8,1024),(1,4096),(8,4096))
TASKS=('bpb1024','bpb4096','vt1','vt2','vt4','vt8','vt16','hellaswag','ARC-Easy','ARC-Challenge','piqa','lambada')

def flops(p,b,t,types):
    d=3072
    # Algorithmic FLOPs (multiply/add counted separately). Triangular prefill.
    s=t*(t+1)//2
    a0=2*d*(3072+1024*2+3072)*t+4*d*s
    # GDP z,v,k,q,b,a and out; 3 Householder writes and one read.
    g0=2*d*(3072*2+9216+1536+512+288+96)*t+2*4*11264*t+(3*4+2)*96*32*64*t
    ff0=4*d*12288*t
    sub=types[14:38]
    outer=types[:14]+types[38:]
    def count(k):return outer.count(k)+p.m*sub.count(k)
    a=a0*count('full_attention')
    g=g0*count('linear_attention')
    ff=ff0*count('mlp')
    tail=p.k-p.m
    # Physical transport uses dense A @ V, including masked zeros.
    a+=3*tail*(2*d*(1024+3072)*t+2*d*t*t*(p.n if p.family=='TAIL-BIN' else 1))
    if tail:a+=3*2*d*t*t  # materialize the three saved attention matrices once
    if p.family in ('TAIL-AG','FREEZE'):g+=g0*tail*sub.count('linear_attention')
    if p.family=='FREEZE':ff+=ff0*tail*sub.count('mlp')
    return dict(attention_flops=b*a,gdp_flops=b*g,mlp_flops=b*ff)

def latency(net,pt,b,t,ids,ping):
    batch=torch.as_tensor(ids[:b,:t],device=net.device,dtype=torch.long)
    def forward():return net.head(net.forward(batch,pt)[:,-1])
    for i in range(10):
        ping('warmup',pt.name,i)
        forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    for i in range(50):
        ping('timing',pt.name,i)
        start=time.perf_counter()
        forward()
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    return dict(point=pt.name,batch=b,length=t,warmup=10,repeats=50,median_ms=st.median(times),
                peak_gib=torch.cuda.max_memory_allocated()/2**30,**flops(pt,b,t,net.config.layer_types),
                times_ms=' '.join(f'{x:.4f}' for x in times))

def bpb(net,p,ds,ping,batch):
    acc=[]
    for i in range(0,len(ds['ids']),batch):
        ping('quality',p.name,i)
        x=torch.as_tensor(ds['ids'][i:i+batch],device=net.device,dtype=torch.long)
        h=net.forward(x,p)[:,:-1].reshape(-1,3072)
        y=x[:,1:].reshape(-1)
        nll=torch.cat([F.cross_entropy(net.head(h[j:j+512]).float(),y[j:j+512],reduction='none')
                       for j in range(0,len(y),512)])
        acc.extend((nll.view(len(x),-1).sum(-1)/math.log(2)).tolist())
    return np.array(acc),ds['sizes']

def vt(net,p,ds,ping,batch):
    vals=[]
    for i in range(0,len(ds['rows']),batch):
        ping('quality',p.name,i)
        ids,labels=zip(*ds['rows'][i:i+batch])
        x=torch.tensor(ids,device=net.device)
        logits=net.head(net.forward(x,p)[:,-1])[:,ds['colors']]
        vals.extend((logits.argmax(-1)==torch.tensor(labels,device=net.device)).float().tolist())
    return np.array(vals),np.ones(len(vals))

def choices(net,p,ds,ping,batch):
    # Right padding cannot enter any scored prefix under causal attention/GDP.
    # Single teacher-forced pass for the entire target, including multi-token final words.
    flat=sorted(((i,j,len(c),c+o) for i,(c,opts,_) in enumerate(ds) for j,o in enumerate(opts)),
                key=lambda v:len(v[3]))
    ll=[np.zeros(len(opts)) for c,opts,_ in ds]
    greedy=[False]*len(ds)
    for i in range(0,len(flat),batch):
        ping('quality',p.name,i)
        rows=flat[i:i+batch]; n=max(len(x) for a,j,k,x in rows)
        x=torch.tensor([v+[11]*(n-len(v)) for a,j,k,v in rows],device=net.device)
        h=net.forward(x,p)
        hidden=torch.cat([h[z,k-1:len(v)-1] for z,(a,j,k,v) in enumerate(rows)])
        y=torch.cat([x[z,k:len(v)] for z,(a,j,k,v) in enumerate(rows)])
        logits=net.head(hidden).float()
        score=-F.cross_entropy(logits,y,reduction='none')
        exact=logits.argmax(-1)==y
        sizes=[len(v)-k for a,j,k,v in rows]
        sums=torch.stack([s.sum() for s in score.split(sizes)]).tolist()
        hits=torch.stack([s.all() for s in exact.split(sizes)]).tolist()
        for (index,j,k,v),s,hit in zip(rows,sums,hits):
            ll[index][j]=s
            greedy[index]=hit
        del logits,hidden,h
    acc=[int(greedy[i] if len(o)==1 else ll[i].argmax()==l) for i,(c,o,l) in enumerate(ds)]
    return np.array(acc),np.ones(len(ds)),np.array([ll[i][r[2]] for i,r in enumerate(ds)])

def inputs():
    data={}
    for t in (1024,4096):
        with np.load(f'data/bpb{t}.npz') as f:data['bpb'+str(t)]=dict(f)
    z=json.loads(Path('data/vt.json').read_text())
    for name in TASKS:
        if name.startswith('vt'):data[name]=dict(rows=z['sets'][name],colors=[x[0] for x in z['colors']])
        elif not name.startswith('bpb'):data[name]=json.loads(Path('data/'+name+'.json').read_text())
    return data

def schedule(pts):
    # Before expensive measurements, complete the prespecified primary contrast.
    priority=[p for p in pts if not p.family.startswith('TAIL') or (p.m,p.n)==(2,2)]
    def emit(group,tasks):
        for task in tasks:
            for p in group:yield p,task
    core=list(pts[:5])+[p for p in pts if p.name in ('FREEZE(2)','TAIL-A(2,2,a)','TAIL-AG(2,2,a)','TAIL-BIN(2,2,a)')]
    yield from emit(core,[SHAPES[0],TASKS[0]])
    yield from emit(pts,[SHAPES[0],TASKS[0]])
    yield from emit(priority, [*TASKS[1:],*SHAPES[1:]])
    yield from emit(pts, [*TASKS[1:],*SHAPES[1:]])

def evaluate(net,out,ping):
    checks(net,net.device,out/'parity_gpu.json')
    ping('3a.0','start',0)
    short=diagnostic(net,out,ping)
    pts=grid(short)
    data=inputs()
    timings=[];visited=set();errors=[]
    write(out/'grid.csv',[dict(point=p.name,selected=int(p in pts),k=p.k,m=p.m,n=p.n,version=p.mode) for p in grid()])
    for p,task in schedule(pts):
        if (p,task) in visited:continue
        visited.add((p,task))
        print('3a.1',p.name,task,flush=True)
        for retry in range(2):
            try:
                if isinstance(task,tuple):
                    timings.append(latency(net,p,*task,data['bpb4096']['ids'],ping))
                    write(out/'timing.csv',timings)
                else:
                    scoring,batch=(bpb,8 if task=='bpb1024' else 2) if task.startswith('bpb') else (
                        (vt,8) if task.startswith('vt') else (choices,48))
                    result=scoring(net,p,data[task],ping,1 if retry else batch)
                    assert all(np.isfinite(v).all() for v in result)
                    target=out/'paired'/(p.name+'__'+task+'.npz')
                    with target.with_suffix('.tmp').open('wb') as f:np.savez(f,*result)
                    target.with_suffix('.tmp').replace(target)
                break
            except torch.cuda.OutOfMemoryError:
                net.clear()
                if retry or isinstance(task,tuple):
                    errors.append(dict(point=p.name,task=str(task),reason='OOM'))
                    write(out/'skipped.csv',errors)
                    break
            gc.collect();torch.cuda.empty_cache()
    return 'partial' if errors else 'complete'

if __name__=='__main__':
    import os
    from model import Model
    end=float(os.environ['DORY_END'])
    out=Path('results')
    (out/'paired').mkdir(parents=True,exist_ok=True)
    last=0
    def ping(stage,point,i):
        global last
        if time.time()>end-20:raise TimeoutError('budget')
        if time.time()>last+25:
            tmp=out/'progress.tmp'
            tmp.write_text(json.dumps(dict(stage=stage,point=point,offset=i,ts=time.time())))
            tmp.replace(out/'progress.json')
            last=time.time()
    assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    with torch.inference_mode():
        try:
            status=evaluate(Model('cuda'),out,ping)
        except TimeoutError:
            status='budget'
    (out/'worker_status.json').write_text(json.dumps(dict(status=status)))
