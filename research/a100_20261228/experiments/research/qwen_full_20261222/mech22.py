from common18 import *
from matrix22 import *
from probe_data import VT
from model import hf,polynomial,original
import transfer, torch, math
from train import schedule
from torch.nn import functional as F
import numpy as np
from types import SimpleNamespace
C=SimpleNamespace(q=None,src=None,p=None,active=False,heads={},alpha=0.,watch=None,r=4)
def sparse_filter(v,p,r):
    # Evaluate P_r(A)V without materializing dense powers. Source positions stabilize within 33 hops.
    pos=p;z=0.;mass=0
    batch=torch.arange(p.size(0),device=p.device)[:,None]
    for k in range(1,min(33,r)+1):
        a=math.comb(r,k);mass+=a
        z=z+(a/(2.**r-1))*v[batch,pos].float()
        pos=p.gather(1,pos)
    if r>33:z=z+((2.**r-1-mass)/(2.**r-1))*v[batch,pos].float()
    return z.to(v.dtype)

def wrap(native):
    def forward(module,query,key,value,attention_mask,*args,**kw):
        y,a=native(module,query,key,value,attention_mask,*args,**kw)
        i=module.layer_idx
        if C.watch is not None:
            rows=a[:,:,C.q].detach().float()
            sm=rows.gather(-1,C.src[:,None,None].expand(-1,rows.size(1),1)).squeeze(2)
            v=torch.stack([sm,-(rows*rows.clamp_min(1e-30).log()).sum(-1),rows[:,:,0]],-1).sum(0)
            C.watch[i]=C.watch.get(i,0)+v
        if i not in C.heads:return y,a
        selected=C.heads[i]
        if isinstance(selected,int):selected=[selected]
        v=value.repeat_interleave(module.num_key_value_groups,dim=1)
        result=y.clone()
        for h in selected:
            base=y[:,:,h,:]
            if C.active:
                z=sparse_filter(v[:,h],C.p,C.r)
            else:
                ah=a[:,h];op=getattr(C,'op','native')
                if op=='no_sink':
                    b=ah.clone();b[...,0]=0
                    t=b.float().sum(-1,keepdim=True)
                    ah=torch.where(t>0,b.float()/t.clamp_min(1e-25),ah.float()).to(ah.dtype)
                if op.startswith('top'):
                    prob,idx=ah.topk(int(op[3:]),-1)
                    ah=torch.zeros_like(ah).scatter_(-1,idx,prob/prob.sum(-1,keepdim=True))
                if op=='temp':
                    b=ah.float().square()
                    ah=(b/b.sum(-1,keepdim=True)).to(ah.dtype)
                z=2*base if op=='scale' else polynomial(ah,v[:,h],C.r,base if op=='native' else None)
            result[:,:,h,:]=z if C.active else (base.float()+C.alpha*(z.float()-base.float())).to(base.dtype)
        return result,a
    return forward

hf.eager_attention_forward=wrap(original)
def init_watch(q,src,p):
    C.q=q;C.src=src;C.p=p
    if getattr(C,'causal_oracle',False) and p is not None:
        indices=torch.arange(p.size(1),device=p.device)[None,:]
        C.p=torch.where(p>indices,indices,p)
def heads_info(watch,n,tag):
    rows=[]
    for i,totals in sorted(watch.items()):
        for h,(s,e,b) in enumerate((totals/n).tolist()):
            rows.append(dict(tag=tag,layer=i,head=h,s=s,entropy=e,sink=b,s16=s**16,s32=s**32))
    assert rows
    return rows

@torch.no_grad()
def evaluate(m,data,dest,tag,ds=DS,bs=16,prefix=None,reference=True):
    d=dest/tag;d.mkdir(exist_ok=True)
    records=[];hashes={};sums={};nrows=0;acc={}
    m.eval();tick=time.monotonic()
    for depth in ds:
        rows=dataset(data,depth)
        x=rows['x'];src=rows['src'];q=rows['q'];p=rows['p'];target=rows['y']
        fingerprint=digest(x,target,p);hashes[depth]=fingerprint
        if reference:assert fingerprint==read(Path('../qwen_followup_20261218/results/20261218_0/oracle/done.json'))['splits'][str(depth)]
        if prefix is not None:
            offset=len(prefix)
            x=np.concatenate([np.broadcast_to(prefix,(512,offset)),x],1)
            q+=offset;src=src+offset
            p=np.concatenate([np.tile(np.arange(offset),(512,1)),p+offset],1)
        out=d/f'd{depth}.npz'
        if out.exists():
            obj=np.load(out)
            assert str(obj['sha'])==fingerprint and np.array_equal(obj['target'],target)
            logits=obj['logits']
            saved={int(k[2:]):torch.tensor(obj[k],device='cuda') for k in obj.files if k.startswith('l_')}
        else:
            saved={};C.watch=saved
            preds=[]
            for j in range(0,512,bs):
                sl=slice(j,j+bs)
                init_watch(q,torch.as_tensor(src[sl],device='cuda'),torch.as_tensor(p[sl],device='cuda',dtype=torch.long))
                logits=transfer.scores(m,data,torch.as_tensor(x[sl],device='cuda'))
                assert torch.isfinite(logits).all()
                preds.append(logits.cpu().numpy())
                if j==0 or (j+bs)%128==0:report(dest,tag=tag,depth=depth,n=min(512,j+bs),seconds=time.monotonic()-tick)
            logits=np.concatenate(preds)
            tmp=d/'writing.npz'
            np.savez(tmp,logits=logits,target=target,sha=fingerprint,**{f'l_{k}':v.cpu().numpy() for k,v in saved.items()})
            tmp.replace(out)
        C.watch=None
        if depth<=8:
            nrows+=512
            for k,v in saved.items():sums[k]=sums.get(k,0)+v
        guess=logits.argmax(-1)
        acc[depth]=float((guess==target).mean())
        for off,order in enumerate(('direct','shuffle')):
            pred=guess[off::2].reshape(4,-1)
            records.append(dict(name=tag,depth=depth,order=order,n=256,accuracy=float((guess[off::2]==target[off::2]).mean()),constant=float((pred==pred[0]).all(0).mean()),all_four=float((pred==target[off::2].reshape(4,-1)).all(0).mean()),sha256=fingerprint))
        table(d/'accuracy.csv',records)
    heads=heads_info(sums,nrows,tag) if sums else []
    if heads:table(d/'heads.csv',heads)
    put(d/'metrics.json',dict(accuracy=acc,hashes=hashes,seconds=time.monotonic()-tick,sbar=max([t['s'] for t in heads] or [0.])))
    return acc,heads

def restore(params,path):
    weights=torch.load(path,map_location='cpu',weights_only=True)
    assert set(weights)==set(params)
    with torch.no_grad():
        for k,w in params.items():w.copy_(weights[k])

def intervene():
    dest=output();ts=time.monotonic()
    assert read(Path('../qwen_followup_20261218/results/20261218_0/oracle/done.json'))['passed']
    data=VT();m=transfer.load();result={}
    for tag in ['frozen','pilot11']:
        if tag=='pilot11':
            params,_=transfer.attach(m,SELECT,'vanilla')
            restore(params,PILOT/'adapter.pt')
        for mode in ('native','oracle64'):
            C.active=mode=='oracle64';C.heads=SELECT if C.active else {};C.r=64;C.alpha=1.
            result[tag+'_'+mode]=evaluate(m,data,dest,tag+'_'+mode,bs=state().get('bs',16))[0]
    table(dest/'oracle_vs_native.csv',[dict(model=tag,depth=d,native=result[tag+'_native'][d],oracle=result[tag+'_oracle64'][d],delta=result[tag+'_oracle64'][d]-result[tag+'_native'][d]) for tag in ('frozen','pilot11') for d in DS])
    put(dest/'done.json',dict(seconds=time.monotonic()-ts,by_depth=result))

def repeat():
    seed=11;dest=output();ts=time.monotonic();data=VT();m=transfer.load()
    C.active=False;C.heads={};paramspec(state(),seed)
    params,_=transfer.attach(m,SELECT,'vanilla')
    init=digest(*(p.detach().cpu().numpy() for p in params.values()))
    old=read(PILOT/'done.json');assert old['initial']==init,(old['initial'],init)
    opt=torch.optim.AdamW(params.values(),lr=.0001,weight_decay=.01)
    start=0;ck=dest/'resume.pt';spent=0.
    if ck.exists():
        a=torch.load(ck,map_location='cpu',weights_only=True);start=a['i'];spent=a['spent']
        with torch.no_grad():
            for n,p in params.items():p.copy_(a['params'][n])
        opt.load_state_dict(a['opt'])
    m.train();stream=hashlib.sha256();tick=time.monotonic()
    for i in range(500):
        cap=(1,2,4,8)[min(3,i*4//500)]
        g=random.Random(800000+seed*10000+i)
        opt.param_groups[0]['lr']=.0001*schedule(i+1,500)
        opt.zero_grad(set_to_none=True);loss=0.
        for b in range(4):
            x,y,_,_=data.make(10000000+seed*100000+i*8+b*2,[g.randint(1,cap) for _ in range(2)],'cuda' if i>=start else 'cpu')
            stream.update(x.cpu().numpy().tobytes());stream.update(y.cpu().numpy().tobytes())
            if i>=start:
                z=F.cross_entropy(transfer.scores(m,data,x),y)*.25
                z.backward();loss+=z.item()
        if i<start:continue
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%25==0:report(dest,step=i+1,loss=loss,seconds=spent+time.monotonic()-tick)
        if (i+1)%100==0:save(ck,dict(i=i+1,spent=spent+time.monotonic()-tick,params={k:p.detach() for k,p in params.items()},opt=opt.state_dict()))
    assert old['stream']==stream.hexdigest(),stream.hexdigest()
    save(dest/'adapter.pt',{n:p.detach().cpu() for n,p in params.items()})
    scores,_=evaluate(m,data,dest,'repeat11',bs=state().get('bs',16))
    prev=read(directory(0)/'intervene/pilot11_native/metrics.json')['accuracy']
    rows=[dict(depth=d,original=prev[str(d)],repeat=scores[d],delta=scores[d]-prev[str(d)],noise=abs(scores[d]-prev[str(d)])) for d in DS]
    table(dest/'noise.csv',rows)
    put(dest/'done.json',dict(seconds=time.monotonic()-ts,initial=init,stream=stream.hexdigest(),steps=500,by_depth={r['depth']:r['noise'] for r in rows},noise=max(r['noise'] for r in rows)))

if __name__=='__main__':
    paramspec(state(),11)
    {'intervene':intervene,'repeat':repeat}[state()['kind']]()
