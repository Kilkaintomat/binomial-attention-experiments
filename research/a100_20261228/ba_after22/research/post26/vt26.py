from common26 import *
from core import X,load,pack,prep,metrics,NEW,transfer,polynomial,torch,np,F
from interventions import sparse,heads
PAIR=[[15,5],[11,4]]
def src26(seed):
    return NEW if seed==11 else Path('results')/('20261222_D_train_'+str(seed))
def causal(p):
    u=torch.arange(p.size(1),device=p.device)[None,:]
    return torch.where(p<=u,p,u)
def wrong_links(row,data,d):
    # Reassign right-hand targets within each level, using only earlier positions.
    x=row['x'];src=np.arange(len(data.start)+2,len(data.start)+528,4)
    ptr=row['p'].copy()
    for b in range(len(ptr)):
        p=ptr[b];level={int(t):0 for t in src if x[b,t] in data.options}
        for k in range(1,33):
            for t in src:
                if int(t) not in level and level.get(int(p[t]))==k-1:level[int(t)]=k
        assert len(level)==132
        groups=[[]for _ in range(33)]
        for t,k in level.items():groups[k].append(t)
        for t in list(src)+[row['q']]:
            if p[t]==t or p[t]>t:continue
            choices=[z for z in groups[level[int(p[t])]] if z<t]
            if len(choices)>1:
                p[t]=choices[(choices.index(int(p[t]))+1)%len(choices)]
    return ptr
def paths():
    idx=torch.arange(len(X.old),device=X.old.device)
    u=idx*0+X.q;seq=[u]
    for _ in range(X.z.size(1)-2):
        u=X.old[idx,u];seq.append(u)
    assert torch.equal(u,X.z[:,-1])
    return torch.stack(seq,1)
def observe(i,h,a):
    z=X.rpath
    u,v=z[:,:-1],z[:,1:]
    batch=torch.arange(len(a),device=a.device)[:,None]
    hit=a.argmax(-1)[batch,u]==v
    mass=a[batch,u,v]
    values=torch.stack((hit[:,0].float(),hit[:,1:].float().mean(1),hit.all(1).float(),mass[:,0].float(),mass[:,1:].float().mean(1), (v<=u).all(1).float(),(a.argmax(-1)[batch[:,0],z[:,-1]]==z[:,-1]).float()),1)
    X.obs[i]=X.obs.get(i,0)+values.detach().float().sum(0)
def custom26(i,out,a,v):
    y=out.clone();h=X.heads[i][0];w=a[:,h];b=out[:,:,h]
    if X.observe26:observe(i,h,w)
    if X.mode26=='plain':return out
    if X.mode26=='raw':
        z=polynomial(w,v[:,h],X.r,b)
    else:
        if X.mode26=='top1':p=w.argmax(-1)
        elif X.mode26=='left':p=causal(X.ptr)
        elif X.mode26=='right':p=causal(X.old)
        elif X.mode26=='wrong':p=causal(X.bad)
        else:raise ValueError(X.mode26)
        z=sparse(v[:,h],p,X.r)
    y[:,:,h]=(b.float()+X.alpha*(z.float()-b.float())).to(out.dtype)
    return y
def setup26(mode,r,alpha=1.,watch=True):
    X.heads=heads(PAIR);X.track=False;X.custom=custom26;X.pre=None
    X.mode26=mode;X.r=r;X.alpha=alpha;X.observe26=watch;X.obs={}
def choices():
    return [('plain',1)]+[(m,r)for m in ('raw','top1','left','right','wrong')for r in RS]
@torch.no_grad()
def measure26(model,data,d,modes,depths,domain,bs):
    model.eval();scores=[];obs=[]
    for depth in depths:
        row=pack(data,depth,domain)
        bad=wrong_links(row,data,depth) if any(m=='wrong' for m,r in modes) else None
        for part,order in enumerate(('direct','shuffle')):
            ids=np.arange(part,512,2);gold=row['y'][ids]
            signature=digest(row['x'][ids],gold)
            for mode,r in modes:
                tag=f'{depth}_{order}_{mode}_{r}'
                p=d/(tag+'.json')
                z=read(p)
                if z is None:
                    setup26(mode,r);pred=[]
                    for j in range(0,len(ids),bs):
                        sl=ids[j:j+bs];x=prep(row,sl);X.rpath=paths()
                        if mode=='wrong':X.bad=torch.as_tensor(bad[sl],device='cuda')
                        pred.append(transfer.scores(model,data,x).cpu().numpy())
                    pred=np.concatenate(pred);assert np.isfinite(pred).all() and set(X.obs)=={11,15}
                    met=metrics(pred,gold,order,depth,mode=mode,r=r,hash=signature)
                    ar=[]
                    for layer,h in PAIR:
                        a=(X.obs[layer]/len(ids)).tolist()
                        ar.append(dict(depth=depth,order=order,mode=mode,r=r,layer=layer,head=h,**dict(zip(('q_hit','copy_hit','path_hit','q_mass','copy_mass','path_legal','color_self'),a))))
                    np.savez_compressed(d/(tag+'.npz'),pred=pred,gold=gold)
                    z=dict(metric=met,heads=ar);put(p,z)
                assert z['metric']['hash']==signature
                scores.append(z['metric']);obs.extend(z['heads'])
                table(d/'metrics.csv',scores);table(d/'rhs.csv',obs)
                report26(d,completed=len(scores),total=len(depths)*2*len(modes),condition=tag,accuracy=scores[-1]['acc'])
    return scores
def work(d,c):
    assert 'A100' in torch.cuda.get_device_name()
    seed=c['seed'];model,data,params=load('new',seed,src26(seed))
    print(torch.cuda.get_device_name(),seed,src26(seed),len(params),flush=True)
    bs=16 if os.environ.get('TRY')=='1' else 8
    if c['phase']=='select':
        row=pack(data,12,260000000);x=prep(row,slice(0,2));X.rpath=paths()
        with torch.no_grad():
            X.custom=None;ref=transfer.scores(model,data,x)
            setup26('raw',16,0.)
            assert torch.equal(transfer.scores(model,data,x),ref)
            setup26('raw',1)
            assert torch.equal(transfer.scores(model,data,x),ref)
            assert set(X.obs)=={11,15}
            put(d/'checks.json',dict(zero=True,identity=True,heads=PAIR))
        out=measure26(model,data,d,choices(),[12],260000000,bs)
    else:
        assert read(OUT/'selection.json')
        out=measure26(model,data,d,choices(),[16,32,1,2,3,4,5,6,7,8],261000000,bs)
    finish26(d,conditions=len(out),seed=seed,phase=c['phase'])
if __name__=='__main__':work(*task())
