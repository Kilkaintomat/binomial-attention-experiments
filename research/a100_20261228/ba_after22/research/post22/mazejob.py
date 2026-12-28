from base import *
import torch,numpy as np,data22
from torch.nn import functional as F
from functools import lru_cache
from soft22 import Net
from f422 import Encoder,coefficients,SimpleNamespace
from train import schedule
data22.PILOT_DATA=Path('prior/dfs')
@lru_cache(1)
def dev12():
    with np.load('pilot/data/dev12.npz') as a:return a['text'],a['read'],a['y']
def raw(s,training,idx):
    x,a,y=data22.mazes('train' if training else 'dev8') if s==8 else dev12()
    return x[idx],a[idx],y[idx]
def inputs(s,train,idx,device,graph):
    x,a,y=raw(s,train,idx);n=s*s
    if graph:
        z=np.arange(n);f=np.zeros((len(x),n,8),np.float32)
        for k,delta in enumerate((-s,s,-1,1)):f[:,:,k]=a[:,z,(z+delta)%n]
        f[:,:,4]=z//s;f[:,:,5]=z%s
        f[np.arange(len(x)),x[:,1]-128,6]=1;f[np.arange(len(x)),x[:,3]-128,7]=1
        x=f
    return dict(x=torch.as_tensor(x,device=device),mask=torch.as_tensor(a,device=device),y=torch.as_tensor(y,device=device).float())
class Text(Net):
    def forward(self,batch,r):
        x=batch['x'];a=batch['mask'];n=a.size(-1);N=x.size(1);b=len(x)
        # Interpolate positional table only for the longer validation size.
        pos=self.pos.weight[:581]
        if N!=581:pos=F.interpolate(pos.T[None],size=N,mode='linear',align_corners=True)[0].T
        z=self.emb(x)+pos
        mask=None
        if self.task=='masked':
            src=x[:,5:4+8*n:8].long()-128
            end=slice(11,4+8*n,8)
            l=a.gather(2,src[:,None].expand(-1,n,-1))
            mask=torch.ones(b,1,N,N,device=x.device,dtype=torch.bool)
            mask[:,0,-n:,-n:]=a;mask[:,0,-n:,end]=l;mask[:,0,end,-n:]=l.transpose(1,2)
            mask[:,0,end,end]=l.gather(1,src[:,:,None].expand(-1,-1,n))
        opts=dict(observe=None,r=r,mask=mask,causal=False,triangle=None,aux=[],valid=N)
        for i,block in enumerate(self.blocks):z=block(z,opts,i)
        return self.head(self.norm(z[:,-n:])).float()
def main(d,c,device='cuda',smoke=False):
    seed=c['seed'];steps=c['steps'];graph=c['kind']=='graph';torch.manual_seed(seed);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if graph:
        m=Encoder(SimpleNamespace(task='maze',method='binomial',hops=16,seed=seed,width=128,layers=4,heads=4,inner_beta=0.)).to(device)
    else:
        m=Text(dict(task=c['kind'],length=581,method=c['method'],blocks=4,dim=256)).to(device)
    init=digest(*(p.detach().cpu().numpy() for p in m.parameters()))
    weight=torch.tensor(2.624768496230807,device=device)
    def measure(batch,r=16):
        y=batch['y']
        if graph:
            a=m(batch).squeeze(-1)
            return F.binary_cross_entropy_with_logits(a,y,pos_weight=weight),a>=0
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            a=m(batch,r)
            return F.cross_entropy(a.transpose(1,2),y.long(),weight=torch.stack([weight*0+1,weight])),a.argmax(-1)
    @torch.no_grad()
    def val(s,r):
        m.eval();hits=[];length=[];loss=[]
        if graph:
            for b in m.blocks:b.fixed_coeff=coefficients('binomial',r).to(device=device,dtype=torch.float32)
        cap=4 if smoke else 1000;bs=128 if graph else 8
        for ix in range(0,cap,bs):
            row=inputs(s,False,np.arange(ix,min(cap,ix+bs)),device,graph)
            e,p=measure(row,r);gold=row['y']
            hits.append((p==gold).all(1));length.append(gold.sum(1)-1);loss.append(e*len(p))
        hits=torch.cat(hits);length=torch.cat(length);subset=length<=8
        return dict(side=s,r=r,exact=float(hits.float().mean()),short=float(hits[subset].float().mean()) if subset.any() else None,nshort=int(subset.sum()),loss=float(sum(loss)/cap))
    bs=2 if smoke else 64 if graph else 32
    ids=np.random.default_rng(seed+987123).integers(0,10000,(steps,bs))
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    warm=max(1,round(steps*.05))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else .5*(1+math.cos(math.pi*(i-warm)/max(1,steps-warm))))
    ck=d/'resume.pt';start=0;trace=[];stream='0'*64;best=(-1.,-1e8);beststep=0
    if ck.exists():
        z=torch.load(ck,map_location=device,weights_only=False)
        m.load_state_dict(z['net']);opt.load_state_dict(z['opt']);sched.load_state_dict(z['sched'])
        start,trace,stream,best,beststep=z['state']
    for i in range(start,steps):
        m.train();opt.zero_grad(set_to_none=True)
        stream=digest(bytes.fromhex(stream),ids[i]);j=i+1
        loss,_=measure(inputs(8,True,ids[i],device,graph),16)
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
        if j%(250 if graph else 1000)==0 or j==steps or j==1:
            a=val(8,16);trace.append(dict(step=j,**a));table(d/'trace.csv',trace);put(d/'progress.json',trace[-1])
            if (a['exact'],-a['loss'])>best:
                best=(a['exact'],-a['loss']);beststep=j;save(d/'model.pt',m.state_dict())
        if j%1000==0 or j==steps:save(ck,dict(net=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),state=(j,trace,stream,best,beststep)))
    m.load_state_dict(torch.load(d/'model.pt',map_location=device,weights_only=True))
    res=[val(size,r) for r in ([16,32] if graph or c['method']=='B-lin' else [1]) for size in [8,12]]
    table(d/'metrics.csv',res)
    finish(d,exact8=res[0]['exact'],exact12=res[1]['exact'],short8=res[0]['short'],passed=(res[0]['short'] or 0)>=.9,beststep=beststep,init=init,stream=stream)
if __name__=='__main__':main(*args())
