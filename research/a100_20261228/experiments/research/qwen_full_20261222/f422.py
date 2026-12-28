"""DFS 8x8, November hyperparameters, freshly generated train/validation only."""
from common18 import *
import sys,math,torch
import numpy as np
from types import SimpleNamespace
sys.path.insert(0,str(Path('../../src').resolve()))
from transport_reasoning.models import Encoder
from transport_reasoning.filters import coefficients
from data22 import maze_batch
from torch.nn import functional as F
def run(c,d,device='cuda'):
    seed=c['seed'];steps=c['steps'];r=c['r']
    if device=='cuda':paramspec(c,seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    def data(train,swap=False):
        ids=np.arange(10000 if train else 1000)
        x,y,_,a=maze_batch('nodes',ids,train,swap,november=True)
        return {k:torch.as_tensor(v,device=device) for k,v in dict(x=x,mask=a,y=y).items()}
    train=data(True);valid=data(False);retarget=data(False,True)
    cfg=SimpleNamespace(task='maze',method=('binomial' if r!=1 else 'onehop'),hops=r,seed=seed,width=128,layers=4,heads=4,inner_beta=0.)
    m=Encoder(cfg).to(device)
    init=digest(*(p.detach().cpu().numpy() for p in m.parameters()))
    w=torch.tensor(2.624768496230807,device=device)
    def err(batch):
        pred=m(batch).squeeze(-1)
        return F.binary_cross_entropy_with_logits(pred,batch['y'].float(),pos_weight=w),pred>=0
    @torch.no_grad()
    def val(v):
        m.eval();n=len(v['x']);loss=0;pred=[]
        for i in range(0,n,128):
            b={k:t[i:i+128] for k,t in v.items()}
            l,p=err(b);loss+=len(p)*float(l);pred.append(p)
        p=torch.cat(pred);equal=(p==v['y']).all(1)
        f1=float(2*(p*v['y']).sum()/(p.sum()+v['y'].sum()))
        return float(equal.float().mean()),loss/n,p,equal,f1
    def change(k):
        for b in m.blocks:b.fixed_coeff=coefficients('binomial',k).to(device=device,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    warm=max(1,round(steps*.05))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else .5*(1+math.cos(math.pi*(i-warm)/max(1,steps-warm))))
    best=(-1.,-1.e20);beststep=0;start=0;log=[];stream='0'*64;elapsed=0.
    ck=d/'resume.pt'
    if ck.exists():
        o=torch.load(ck,map_location='cpu',weights_only=True)
        m.load_state_dict(o['model']);opt.load_state_dict(o['opt']);sched.load_state_dict(o['sched'])
        start=o['step'];best=o['best'];beststep=o['beststep'];log=o['log'];elapsed=o['elapsed'];stream=o['stream']
    ids=np.random.default_rng(seed+987123).integers(0,10000,(steps,64))
    tick=time.monotonic()
    for i in range(start,steps):
        stream=hashlib.sha256(bytes.fromhex(stream)+ids[i].tobytes()).hexdigest()
        m.train();opt.zero_grad(set_to_none=True)
        idx=torch.as_tensor(ids[i],device=device)
        loss,_=err({k:v[idx] for k,v in train.items()});loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step();j=i+1
        if j==1 or j%250==0 or j==steps:
            a,l,_,_,f=val(valid);row=dict(step=j,solved=a,val_loss=l,f1=f,loss=float(loss),seconds=elapsed+time.monotonic()-tick)
            log.append(row);table(d/'trace.csv',log);report(d,**row)
            if (a,-l)>best:
                best=(a,-l);beststep=j;save(d/'model.pt',m.state_dict())
            if j%1000==0 or j==steps:
                save(ck,dict(step=j,best=best,beststep=beststep,model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),stream=stream,log=log,elapsed=row['seconds']))
    m.load_state_dict(torch.load(d/'model.pt',map_location=device,weights_only=True))
    results=[]
    for k in ([1] if r==1 else [1,2,4,8,16,32,64]):
        change(k)
        a,l,p,h,f=val(valid);b,_,p2,h2,_=val(retarget)
        results.append(dict(r=k,exact=a,retarget=b,both=float((h&h2).float().mean()),changed=float((p!=p2).any(1).float().mean()),f1=f))
    table(d/'curve.csv',results)
    put(d/'done.json',dict(seed=seed,steps=steps,best_step=beststep,val_id=best[0],passed=best[0]>=.9,seconds=log[-1]['seconds'],parameters=sum(p.numel() for p in m.parameters()),stream=stream,init=init))
if __name__=='__main__':run(state(),output())
