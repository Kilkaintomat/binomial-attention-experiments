from vt26 import *
from adapt import perplexity
from train import schedule
import random

def right_edges(data,x,q):
    # Right-hand occurrence of the parent -> value of that parent's assignment.
    right=np.arange(len(data.start)+2,len(data.start)+528,4)
    ptr=np.broadcast_to(np.arange(x.shape[1]),x.shape).copy()
    for b,row in enumerate(x):
        lut={row[t-2]:t for t in right}
        assert len(lut)==132
        for t in right:ptr[b,t]=lut.get(row[t],t)
        ptr[b,q]=lut[row[q]]
    ops=x[:,right-1]
    sources=[np.full((len(x),1),q),np.stack([right[v==data.copy[0]]for v in ops]),np.stack([right[v==data.assign[0]]for v in ops])]
    return [(u,np.take_along_axis(ptr,u,axis=1))for u in sources]
def supervise26(i,out,a,v):
    # Use causal probabilities of the actual attention. The targets never enter the values.
    h=X.heads[i][0];w=a[:,h]
    b=torch.arange(len(w),device=w.device)[:,None]
    for u,t in X.right26:
        keep=t<=u
        prob=w[b,u,t].float().clamp_min(1.e-30)
        X.aux26.append(-prob.log().masked_fill(~keep,0.).sum()/keep.sum().clamp_min(1))
    if X.alpha==0:return out
    y=out.clone();base=out[:,:,h]
    z=polynomial(w,v[:,h],X.r,base)
    y[:,:,h]=(base.float()+X.alpha*(z.float()-base.float())).to(out.dtype)
    return y
def learn26(d,c):
    seed=c['seed'];arm=c['arm'];steps=c['steps'];micro=2 if os.getenv('TRY')=='1' else 1
    model,data,params=load('new',seed,src26(seed))
    init=digest(*(p.detach().cpu().numpy() for p in params.values()))
    X.custom=None;X.pre=None;X.track=False;X.heads=heads(PAIR)
    ref=read(OUT/f'4_base_{seed}'/'before.json')
    if not ref:
        ref=dict(init=init,ppl=perplexity(model));put(d/'before.json',ref)
    assert ref['init']==init
    opt=torch.optim.AdamW(params.values(),lr=1.e-4,weight_decay=.01)
    ck=d/'resume.pt';trace=[];start=0;stream='0'*64;elapsed=0.
    if ck.exists():
        a=torch.load(ck,map_location='cpu',weights_only=False)
        with torch.no_grad():
            for n,p in params.items():p.copy_(a['params'][n])
        opt.load_state_dict(a['opt']);start,stream,trace,elapsed=a['state']
    model.train()
    tick=time.monotonic()
    for i in range(start,steps):
        rng=random.Random(310000000+seed*100000+i)
        rows=[data.row(320000000+seed*100000+i*8+k,rng.randint(1,8),bool(k%2)) for k in range(8)]
        x=np.array([r[0]for r in rows]);y=np.array([r[1]for r in rows]);q=rows[0][2]
        stream=digest(bytes.fromhex(stream),x,y)
        groups=right_edges(data,x,q)
        X.custom=supervise26 if arm!='base' else None
        X.r=rng.choice([4,8,16]);X.alpha=min(i/100,1.) if arm=='link_move' else 0.
        opt.param_groups[0]['lr']=schedule(i+1,steps)*.0001
        opt.zero_grad(set_to_none=True);main=aux=0.
        for b in range(0,8,micro):
            sl=slice(b,b+micro)
            X.right26=[(torch.as_tensor(u[sl],device='cuda'),torch.as_tensor(t[sl],device='cuda'))for u,t in groups]
            tokens=torch.as_tensor(x[sl],device='cuda');X.aux26=[]
            if i==0 and b==0:
                hook=X.custom;X.custom=None
                with torch.random.fork_rng(devices=[tokens.device.index]):
                    control=transfer.scores(model,data,tokens).detach()
                X.custom=hook
            scores=transfer.scores(model,data,tokens)
            if i==0 and b==0:
                assert torch.equal(control,scores.detach())
                put(d/'identity.json',dict(ok=True,alpha=X.alpha))
            ce=F.cross_entropy(scores,torch.as_tensor(y[sl],device='cuda'))
            if arm!='base':assert len(X.aux26)==6
            reg=torch.stack(X.aux26).mean() if X.aux26 else ce.new_zeros(())
            ((ce+reg*c['lam'])*micro/8).backward()
            main+=ce.item()*micro/8;aux+=reg.item()*micro/8
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
        j=i+1;spent=elapsed+time.monotonic()-tick
        if j==1 or j%10==0 or j==steps:
            t=dict(step=j,loss=main,edge_loss=aux,r=X.r,alpha=X.alpha,seconds=spent)
            trace.append(t);report26(d,**t);table(d/'trace.csv',trace)
        if j%100==0 or j==steps:
            save(ck,dict(state=(j,stream,trace,spent),opt=opt.state_dict(),params={n:p.detach().cpu() for n,p in params.items()}))
    save(d/'adapter.pt',{n:p.detach().cpu()for n,p in params.items()})
    model.eval();X.custom=None;after=perplexity(model)
    if arm!='base':
        baseline=read(OUT/f'4_base_{seed}'/'done.json')
        if baseline:assert baseline['stream']==stream and baseline['init']==init
    finish26(d,seed=seed,arm=arm,init=init,stream=stream,steps=steps,ppl_before=ref['ppl'],ppl_after=after,train_s=trace[-1]['seconds'])
def infer26(d,c):
    seed=c['seed'];arm=c['arm'];split=c['phase']
    model,data,_=load('new',seed,OUT/f'4_{arm}_{seed}')
    all_modes=[('plain',1)]+[(m,r)for m in ('raw','top1')for r in RS]
    if split=='fresh':assert read(OUT/'selection4.json')
    metrics=measure26(model,data,d,all_modes,[12] if split=='select' else [16,32,1,2,3,4,5,6,7,8],
                      330000000 if split=='select' else 331000000,16 if os.getenv('TRY')=='1' else 8)
    if split=='fresh':
        pick=read(OUT/'selection4.json')
        setup26(pick['mode'],pick['r'],watch=False)
        ppl=perplexity(model)
        ref=read(OUT/f'4_{arm}_{seed}'/'done.json')['ppl_before']
        put(d/'ppl.json',dict(mode=pick['mode'],r=pick['r'],ppl=ppl,before=ref,change_percent=100*(ppl/ref-1.)))
    finish26(d,seed=seed,arm=arm,phase=split,conditions=len(metrics))
if __name__=='__main__':
    dest,c=task()
    (learn26 if c['phase']=='train' else infer26)(dest,c)
