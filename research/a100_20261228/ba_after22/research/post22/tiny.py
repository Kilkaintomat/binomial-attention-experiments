from base import *
import numpy as np,torch
from soft22 import Net, F
from train import schedule
from functools import lru_cache
from contextlib import nullcontext
DEPTHS=[1,2,3,4,5,6,7,8,12,16,32]
def graph(seed,d,order,fmt):
    g=random.Random(seed);width=33 if fmt=='facts' else d+1
    names=g.sample(range(128,384),132)
    cols=g.sample(range(16,20),4)
    rows=[]
    for i in range(width):
        for k in g.sample(range(4),4):
            p=33*k+i
            rows.append([names[p],3 if i else 2,names[p-1] if i else cols[k],1])
    if order=='shuffle':g.shuffle(rows)
    x=(list(range(50,64)) if fmt=='facts' else [])+sum(rows,[])+[4]
    if fmt=='pad':x=[0]*(543-len(x))+x
    if fmt!='short':assert len(x)==543
    return [(x+[names[33*k+d]],cols[k]-16) for k in range(4)]
def verify(x,y,d):
    start=next(i for i,t in enumerate(x) if t>=128)
    assert 0 not in x[start:]
    a={x[i]:x[i+2] for i in range(start,len(x)-2,4)}
    v=x[-1];chain=[]
    for _ in range(d+1):
        assert v>=128
        j=x.index(v,start);chain.append(j);v=a[v]
    assert v==16+y and x[-2]==4
    return chain
def audit(folder):
    rows=[]
    for i,fmt in enumerate(('short','pad','facts')):
        x,y=graph(70+i,1,'direct',fmt)[0];path=verify(x,y,1);n=len(x)
        pad=np.array(x)==0;mask=np.tril(np.ones((n,n),bool))&(~pad[None]|np.eye(n,dtype=bool))
        assert not mask[~pad][:,pad].any()
        np.savetxt(folder/f'attention_{fmt}.csv',mask.astype(int),fmt='%d',delimiter=',')
        row=dict(format=fmt,tokens=x,attention_file=f'attention_{fmt}.csv',padding=pad.tolist(),positions=list(range(n)),readout=n-1,query=x[-1],path=path,target=['red','blue','green','gold'][y],token_id=16+y,label=y,pad_id=0)
        print(row,flush=True);rows.append(row)
    for d in DEPTHS:
        for order in ('direct','shuffle'):
            for i in range(64):
                g=graph(300000+d*1000+i,d,order,'facts')
                assert sorted(y for _,y in g)==list(range(4))
                for x,y in g:verify(x,y,d)
    put(folder/'examples.json',rows)
def tensors(rows):
    a,b=zip(*rows)
    return np.asarray(a,np.int32),np.asarray(b,np.int64)
@lru_cache(80)
def dev(fmt,d,order):
    return tensors([row for i in range(64) for row in graph(300000+d*1000+i,d,order,fmt)])
def settings(method,fmt,blocks=4,dim=256):
    return dict(task='vt',method=method,blocks=blocks,dim=dim,length=544 if fmt!='short' else 34,padding='masked' if fmt=='pad' else 'dense')
def sample(i,d,seed,fmt):
    rg=random.Random(seed*10**8+i)
    return tensors([graph(10**11+seed*10**8+i*64+k,d,rg.choice(('direct','shuffle')),fmt)[rg.randrange(4)] for k in range(32)])
def passes(net,x,r=1,l=1,watch=None):
    with torch.autocast('cuda',dtype=torch.bfloat16):return net(torch.as_tensor(x,device='cuda'),r=r,loops=l,observe=watch)[0][:,0].float()
@torch.no_grad()
def test(net,fmt,depths,r=1,l=1,n=256,tracker=None):
    z=[];net.eval()
    for d in depths:
        for mode in ['direct','shuffle']:
            x,y=dev(fmt,d,mode)
            preds=[]
            for b in range(0,n,32):
                s=x[b:b+32]
                if tracker:tracker.prepare(s,d,mode)
                preds.extend(passes(net,s,r,l,tracker).argmax(-1).tolist())
            ok=np.asarray(preds)==y[:n]
            z.append(dict(depth=d,order=mode,r=r,L=l,acc=float(ok.mean()),all4=float(ok.reshape(-1,4).all(1).mean()),n=n,sha=digest(x[:n],y[:n])))
    net.train()
    return z
def avg(rows,order=None):return statistics.mean(v['acc'] for v in rows if not order or v['order']==order)
def gate(rows,th):
    return all(avg(rows,o)>=th and (len(rows)<=2 or all(avg([v for v in rows if v['depth']==d],o)>=.85 for d in range(1,7))) for o in ('direct','shuffle'))
def fit(dest,c):
    seed=c.get('seed',11);steps=c['steps'];fmt=c['fmt'];mode=c['mode'];lr=c['lr']
    isfull=mode in ('curr','F1');method=c.get('method','V0')
    torch.manual_seed(seed);conf=settings(method,fmt,c.get('blocks',4),c.get('dim',256));net=Net(conf).cuda()
    init=digest(*(p.detach().cpu().numpy() for p in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,fused=True)
    ck=dest/'resume.pt';start=stage=0;bounds=[];stream='0'*64;trace=[];elapsed=0.
    if ck.exists():
        a=torch.load(ck,weights_only=False,map_location='cpu');net.load_state_dict(a['net']);opt.load_state_dict(a['opt'])
        start,stage,bounds,stream,trace,elapsed=a['state']
    if mode=='F1':
        from compare import diagnostics,final
        if not start:diagnostics(net,fmt,dest,'before')
    fixed=c.get('bounds')
    t=time.monotonic()
    for i in range(start,steps):
        rg=random.Random(i+seed*100000)
        if fixed:stage=sum(i>=k for k in fixed)
        low,high=[(1,2),(3,4),(5,8)][stage]
        d=(rg.randint(1,low-1) if low>1 and rg.random()<.3 else rg.randint(low,high)) if isfull else 1
        x,y=sample(0 if mode=='memo' else i,d,seed,fmt)
        stream=digest(bytes.fromhex(stream),x,y)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=lr*schedule(i+1,steps)
        r=rg.choice((2,4,8)) if method in ('B-lin','B-MLP') else 1
        l=rg.randint(1,4) if method=='L' else 1
        z=passes(net,x,r,l);target=torch.as_tensor(y,device='cuda')
        loss=F.cross_entropy(z,target);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        j=i+1
        if j%100==0 or j==steps or j==1:
            train=float((z.argmax(-1)==target).float().mean())
            row=dict(step=j,loss=float(loss.detach()),stage=stage,train=train,val=None,seconds=elapsed+time.monotonic()-t)
            if isfull and not fixed and stage<2 and j%500==0:
                obs=test(net,fmt,list(range(1,high+1)))
                row['val']=min(avg(obs,o) for o in ('direct','shuffle'))
                if row['val']>=.95 or j-(bounds[-1] if bounds else 0)>=4000:stage+=1;bounds.append(j)
            trace.append(row);table(dest/'trace.csv',trace);put(dest/'progress.json',row);print(row,flush=True)
        if j%1000==0 or j==steps:save(ck,dict(net=net.state_dict(),opt=opt.state_dict(),state=(j,stage,bounds,stream,trace,elapsed+time.monotonic()-t)))
        if mode=='memo' and j>=100 and j%100==0 and train>=.99:
            with torch.no_grad():
                if (passes(net,x).argmax(-1)==target).all():break
    elapsed+=time.monotonic()-t
    save(dest/'model.pt',net.state_dict())
    extra={}
    if mode=='F1':rows,extra=final(net,c,dest)
    else:rows=test(net,fmt,list(range(1,9)) if isfull else [1])
    table(dest/'metrics.csv',rows)
    if mode=='memo':
        with torch.no_grad():train=float((passes(net,x).argmax(-1)==target).float().mean())
    passed=train>=.99 if mode=='memo' else gate(rows,.9 if fmt=='facts' else .95)
    finish(dest,passed=passed,direct=avg(rows,'direct'),shuffle=avg(rows,'shuffle'),train=train,steps=j,bounds=bounds,stream=stream,init=init,seconds=elapsed,params=sum(p.numel() for p in net.parameters()),**extra)
if __name__=='__main__':
    dest,c=args()
    if c['mode']=='audit':
        audit(dest);finish(dest,examples=3,verified=5632)
    else:fit(dest,c)
