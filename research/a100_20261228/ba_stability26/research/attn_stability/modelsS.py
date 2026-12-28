"""Inputs and native implementations, without test loaders."""
from baseS import *
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from common18 import digest,save
from soft22 import Block
import random

def fixed_ids(split,n=256):
    return np.random.default_rng({'dev8':401882,'val12':401912}[split]).permutation(1000)[:n]

def vt_examples(dep,n=256):
    from smallR import masked_batch
    assert n%8==0
    direct=masked_batch(824000000+dep*10000,n//8,(dep,dep),True,'direct')
    shuffled=masked_batch(824001000+dep*10000,n//8,(dep,dep),True,'shuffle')
    x,y,p=(np.concatenate(a)for a in zip(direct,shuffled))
    pathmask=np.zeros_like(x,dtype=bool)
    for i,line in enumerate(x):
        lut={line[t]:t+2 for t in range(0,528,4)}
        j=len(line)-2;pathmask[i,j]=True
        for _ in range(dep+1):
            j=lut[line[j]];pathmask[i,j]=True
        assert line[j]==16+y[i]
    return x,y,p,pathmask
def vt_qwen(data,x):
    facts=x[:,:528].copy()
    names=np.array(data.name[:192])
    v=facts>=128;facts[v]=names[facts[v]-128]
    # Operators and values are converted from an untouched copy of the input.
    for a,b in [(1,data.end[0]),(2,data.assign[0]),(3,data.copy[0]),*[(16+i,k)for i,k in enumerate(data.options)]]:
        facts[x[:,:528]==a]=b
    pre=lambda seq:np.tile(seq,(len(x),1))
    q=len(data.start)+528+len(data.query)
    return np.column_stack((pre(data.start),facts,pre(data.query),names[x[:,-2]-128],pre(data.suffix))),q

def graph_batch(split,ids,device):
    from mazeR import source26
    x,a,y=source26(split)
    x,a,y=x[ids],a[ids],y[ids].astype(np.int64)
    n=a.shape[-1];side=math.isqrt(n);i=np.arange(n)
    f=np.zeros((len(a),n,8),np.float32)
    for k,delta in enumerate((-side,side,-1,1)):f[:,:,k]=a[:,i,(i+delta)%n]
    f[:,:,4]=(i//side)/(side-1);f[:,:,5]=(i%side)/(side-1)
    f[np.arange(len(a)),x[:,1]-128,6]=1
    f[np.arange(len(a)),x[:,3]-128,7]=1
    return dict(x=torch.as_tensor(f,device=device),mask=torch.as_tensor(a[:,None],device=device).bool(),y=torch.as_tensor(y,device=device))
def block(blk,z,mask):
    return blk(z,dict(mask=mask,causal=False,observe=None,r=1,triangle=None,valid=z.size(1),aux=[]),0)
class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Linear(8,256)
        self.blocks=nn.ModuleList(Block(256)for i in range(4))
        self.norm=nn.LayerNorm(256);self.head=nn.Linear(256,2)
    def forward(self,b,l):
        z=self.emb(b['x'])
        for i in [0]+[1,2]*l+[3]:z=block(self.blocks[i],z,b['mask'])
        return self.head(self.norm(z)).float()
def train_graph(d,c,device='cuda',smoke=False):
    s=c['seed'];steps=c.get('steps',24000)
    torch.manual_seed(s);m=Graph().to(device)
    train=graph_batch('train',np.arange(10000 if not smoke else 16),device)
    val=graph_batch('dev8',fixed_ids('dev8',256 if not smoke else 8),device)
    w=torch.tensor([1.,2.62476849623],device=device)
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    ck=d/'resume.pt';start=0;best=(-1.,-1e9);trace=[]
    if ck.exists():
        z=torch.load(ck,map_location=device,weights_only=False)
        m.load_state_dict(z['net']);opt.load_state_dict(z['opt'])
        start,best,trace=z['state']
    for i in range(start,steps):
        rng=np.random.default_rng(815000000+s*100000+i)
        ids=rng.integers(0,len(train['y']),size=4 if smoke else 64)
        b={k:v[ids]for k,v in train.items()};l=int(rng.integers(4,13))
        f=(i+1)/steps
        opt.param_groups[0]['lr']=.0003*(min(1.,f/.05)if f<.05 else .5*(1+math.cos(math.pi*(f-.05)/.95)))
        m.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            loss=F.cross_entropy(m(b,l).transpose(1,2),b['y'],weight=w)
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (i+1)%200==0 or i==0:progress(d,step=i+1,loss=loss.item(),T=l)
        if (i+1)%1000==0 or i+1==steps:
            m.eval()
            with torch.no_grad():
                logits=m(val,12)
                acc=float((logits.argmax(-1)==val['y']).all(1).float().mean())
                vloss=F.cross_entropy(logits.transpose(1,2),val['y'],weight=w).item()
            trace.append(dict(step=i+1,exact=acc,loss=vloss));table(d/'training.csv',trace)
            if (acc,-vloss)>best:
                best=acc,-vloss;save(d/'model.pt',m.state_dict())
            save(ck,dict(net=m.state_dict(),opt=opt.state_dict(),state=(i+1,best,trace)))
    done(d,exact=best[0],passed=best[0]>=.8)
def restore(c,device):
    kind=c['family']
    if kind=='graph':m=Graph()
    elif kind=='vt':
        from smallR import make
        m=make(dict(kind='masked',method='L'),device)
    else:
        from mazeR import build
        m=build('masked','L',device,c['T'])
    w=torch.load(c['weight'],map_location='cpu',weights_only=True)
    m.load_state_dict(w['net'] if 'net'in w else w,strict=True)
    return m.to(device).eval()
def inputs(c,device,n=256):
    kind=c['family'];task=c['task']
    if kind=='vt':
        x,y,p,pathmask=vt_examples(c['depth'],n)
        return dict(x=torch.as_tensor(x,device=device),y=torch.as_tensor(y,device=device),
                    ptr=torch.as_tensor(p,device=device),path=torch.as_tensor(pathmask,device=device))
    split='dev8'if task=='maze8' else 'val12';idx=fixed_ids(split,n)
    if kind=='graph':
        b=graph_batch(split,idx,device);b['path']=b['y'].bool();return b
    from mazeR import prepare
    rows_=[prepare(split,np.array([i]),'mix',False,'masked',1800000+int(i),'cpu')for i in idx]
    b={k:torch.cat([a[k]for a in rows_]).to(device)for k in ('x','y','src','a')}
    # Put every occurrence of an on-path identifier and the cell's row delimiter in the path subset.
    count=b['a'].size(-1)
    lut=torch.zeros((len(idx),512),device=device,dtype=torch.bool)
    lut.scatter_(1,b['x'][:,-count:].long(),b['y'].bool())
    b['path']=lut.gather(1,b['x'].long())
    b['path'][:,11:4+count*8:8]=b['y'].bool().gather(1,b['src'])
    return b
def prepare_loop(m,b,kind):
    x=b['x'];B,N=x.shape[:2]
    if kind=='graph':
        return block(m.blocks[0],m.emb(x),b['mask']),b['mask'],[1,2]
    if kind=='vt':
        mask=torch.eye(N,dtype=torch.bool,device=x.device).expand(B,N,N).clone()
        mask.scatter_(2,b['ptr'][:,:,None],True)
        z=m.emb(x)+m.pos.weight[:N]
        for j in (0,1):z=block(m.blocks[j],z,m.triangle[:N,:N])
        return z,mask[:,None],[2,3]
    a=b['a'];n=a.size(-1);src=b['src'];end=slice(11,4+8*n,8)
    pos=m.pos.weight[:581]
    if N!=581:pos=F.interpolate(pos.T[None],size=N,mode='linear',align_corners=True)[0].T
    z=m.emb(x)+pos
    mask=torch.ones(B,1,N,N,device=x.device,dtype=torch.bool)
    cross=a.gather(2,src[:,None].expand(-1,n,-1))
    mask[:,0,-n:,-n:]=a;mask[:,0,-n:,end]=cross
    mask[:,0,end,-n:]=cross.transpose(1,2)
    mask[:,0,end,end]=cross.gather(1,src[:,:,None].expand(-1,-1,n))
    for j in (0,1):z=block(m.blocks[j],z,mask)
    return z,mask,[2,3]
def decode(m,b,kind,z):
    if kind=='graph':z=block(m.blocks[3],z,b['mask'])
    elif kind=='vt':z=z[:,-2]
    else:z=z[:,-b['a'].size(-1):]
    return m.head(m.norm(z)).float()
