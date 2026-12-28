"""A and B. One paired, single-GPU validation run at a time."""
from pathlib import Path
import hashlib, json, os, time, math, sys
import torch
import numpy as np
from torch.nn import functional as F
from model import Small

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def digest(a):
    return hashlib.sha256(a).hexdigest()

def load_maze(part,fmt):
    with np.load('data/'+part+'.npz') as raw:
        return [torch.from_numpy(raw[k]).cuda() for k in (fmt,'y','record','read')]

def unpack(data,idx,oracle):
    x,y,a,b=[z[idx] for z in data]
    return x,y.long(),(a,b) if oracle else None

@torch.no_grad()
def evaluate(m,dataset,oracle,bs,out):
    m.eval()
    preds=[]; targets=[]
    for i in range(0,len(dataset[0]),bs):
        x,y,legal=unpack(dataset,slice(i,i+bs),oracle)
        preds.append(m(x,y.size(1),legal).argmax(-1))
        targets.append(y)
    p=torch.cat(preds).cpu().numpy()
    y=torch.cat(targets).cpu().numpy()
    np.savez(out,p=p,y=y)
    metrics=dict(n=len(p),exact=float(np.mean((p==y).all(1))),accuracy=float((p==y).mean()))
    if p.shape[1]>1:
        metrics['cell_f1']=float(2*(p*y).sum()/max(1,p.sum()+y.sum()))
        for i,k in enumerate(('direct','shuffle')):
            metrics[k]=float(np.mean((p[i::2]==y[i::2]).all(1)))
    else:
        metrics['macro_recall']=float(np.mean([(p[y==i]==i).mean() for i in np.unique(y)]))
    return metrics

def schedule(i,steps):
    f=i/steps
    return f/.05 if f<.05 else .55+.45*math.cos(math.pi*(f-.05)/.95)

def run(job,root):
    name=job['name']
    d=root/name
    d.mkdir(exist_ok=True,parents=True)
    if (d/'done.json').exists():return
    if (d/'spec.json').exists():assert json.loads((d/'spec.json').read_text())==job
    atomic(d/'spec.json',job)
    seed=job['seed']
    task=job['task']
    fmt=job.get('format','text')
    oracle=job.get('mask',False)
    bs=job['batch']
    steps=job['steps']
    print('START',name,flush=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    if task=='maze':
        assert Path('data/maze_ready.json').is_file()
        train=load_maze('train',fmt)
        rng=np.random.default_rng(seed)
        size=len(train[0])
        indices=np.concatenate([rng.permutation(size) for _ in range(math.ceil(steps*bs/size))])[:steps*bs].reshape(steps,bs)
        def batch(i):return unpack(train,indices[i],oracle)
        nc=2
    else:
        from chains import Language
        language=Language(task,seed,steps,bs)
        nc=language.classes
        batch=language.batch
    m=Small(nc,job['r'],job.get('scope','both')).cuda()
    init=digest(b''.join(p.detach().cpu().numpy().tobytes() for p in m.parameters()))
    opt=torch.optim.AdamW(m.parameters(),lr=job['lr'],weight_decay=.01,fused=True)
    start=0; total=0.
    ckpt=d/'resume.pt'
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cuda',weights_only=True)
        m.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        start=state['step'];total=state['seconds']
    stream=hashlib.sha256()
    for i in range(start):
        x,y,_=batch(i)
        stream.update(x.cpu().numpy().tobytes());stream.update(y.cpu().numpy().tobytes())
    stats=dict(name=name,parameters=sum(p.numel() for p in m.parameters()),init=init,steps=steps)
    print(json.dumps(stats),flush=True)
    m.train()
    torch.cuda.synchronize()
    tick=time.monotonic()
    for j in range(start,steps):
        x,y,legal=batch(j)
        stream.update(x.cpu().numpy().tobytes());stream.update(y.cpu().numpy().tobytes())
        i=j+1
        opt.param_groups[0]['lr']=job['lr']*schedule(i,steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=m(x,y.size(1),legal)
            loss=F.cross_entropy(p.flatten(0,1),y.flatten())
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i<=3 or i%25==0 or i==steps:
            torch.cuda.synchronize()
            total+=time.monotonic()-tick
            stats.update(step=i,loss=loss.item(),grad=grad.item(),seconds=total,peak_mib=round(torch.cuda.max_memory_allocated()/2**20),stream=stream.hexdigest())
            print(name,i,round(loss.item(),5),round(total,1),stats['peak_mib'],flush=True)
            atomic(d/'progress.json',stats)
            with (d/'trace.jsonl').open('a') as f:f.write(json.dumps(stats)+'\n')
            if i%100==0 or i==steps:
                torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),seconds=total,step=i),d/'tmp.pt')
                (d/'tmp.pt').replace(ckpt)
            tick=time.monotonic()
    if not start<steps:stats.update(step=steps,stream=stream.hexdigest(),seconds=total)
    if job.get('pair'):
        prev=json.loads((root/job['pair']/'done.json').read_text())
        for key in ('parameters','init','stream'):
            assert prev[key]==stats[key],key
    torch.save(m.state_dict(),d/'model.pt')
    if task=='maze':
        dev=((k,load_maze(k,fmt)) for k in ('dev8','dev12'))
    else:
        dev=language.validation()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        stats['validation']={k:evaluate(m,data,oracle,8 if k=='dev12' else bs,d/(k+'.npz')) for k,data in dev}
    atomic(d/'done.json',stats)
    print('DONE',json.dumps(stats),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    assert 'A100' in torch.cuda.get_device_name()
    for j in json.loads(Path(sys.argv[1]).read_text()):
        run(j,Path('runs'))
    print('COMPLETE',sys.argv[1],flush=True)
