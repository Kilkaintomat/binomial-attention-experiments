from common18 import *
import math,torch
from torch import nn
from torch.nn import functional as F
from data22 import CLASSES,MAZE
def poly(step,x,r):
    u=0.
    for _ in range(r):
        t=step(x);x,u=.5*(x+t),.5*(u+t)
    return u/(1.-2.**-r)
def merge(t):return t.transpose(1,2).flatten(2)
class Entmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx,s):
        x=s.float()/2
        b=x.amax(-1,True);a=b-1.
        for _ in range(20):
            t=(a+b)/2
            large=(x-t).relu().square().sum(-1,True)>1
            a=torch.where(large,t,a);b=torch.where(large,b,t)
        p=(x-b).relu().square()
        p=p/p.sum(-1,True).clamp_min(1e-8)
        ctx.save_for_backward(p)
        return p.to(s.dtype)
    @staticmethod
    def backward(ctx,dy):
        g=ctx.saved_tensors[0].sqrt()
        return (g*(dy-(dy*g).sum(-1,True)/g.sum(-1,True))).to(dy.dtype)
def ff(d):return nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.h=d//8
        self.ln=nn.LayerNorm(d);self.ln2=nn.LayerNorm(d)
        self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,d//2,bias=False);self.v=nn.Linear(d,d//2,bias=False)
        self.o=nn.Linear(d,d,bias=False);self.ff=ff(d)
        self.mode='V0'
    def project(self,l,x,h):return l(x).view(*x.shape[:2],h,self.h).transpose(1,2)
    def values(self,x):return self.project(self.v,x,4).repeat_interleave(2,dim=1)
    def forward(self,x,opt,i):
        t=self.ln(x)
        q=self.project(self.q,t,8);k=self.project(self.k,t,4).repeat_interleave(2,dim=1)
        v=self.values(t);mode=self.mode;mask=opt['mask'];r=opt['r']
        if mode in ('V0','L','V0+','extra') and not opt['observe']:
            f=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=opt['causal'] and mask is None)
            a=None
        else:
            logits=q@k.transpose(-1,-2)/math.sqrt(self.h)
            if mode=='T':logits=logits*self.beta.exp()[None,:,None,None]
            if mask is not None:logits=logits.masked_fill(~mask,-torch.inf)
            elif opt['causal']:logits=logits.masked_fill(~opt['triangle'],-torch.inf)
            if mode=='E':a=Entmax.apply(logits)
            else:a=logits.float().softmax(-1).to(q.dtype)
            if mode.startswith('top'):
                val,idx=a.topk(int(mode[3:]),-1)
                a=torch.zeros_like(a).scatter_(-1,idx,val/val.sum(-1,True))
            if mode=='no_sink':
                clean=a.clone();clean[...,0]=0
                total=clean.sum(-1,True)
                a=torch.where(total>0,clean/total.clamp_min(1e-20),a)
            if mode in ('oracle','oracle_causal'):
                a=F.one_hot(opt['ptr'],num_classes=x.size(1)).to(q.dtype)[:,None].expand_as(a)
            if mode=='mixture':a=a.mean(1,True).expand_as(a)
            if opt['observe']:
                opt['observe'](i,self,a.detach(),t.detach())
            if mode=='H':
                h=-(a.float()*a.float().clamp_min(1e-20).log()).sum(-1)
                opt['aux'].append(h[...,-opt['valid']:].mean())
            if mode=='O':
                ref=opt['edges'];b,u,j=ref
                opt['aux'].append(-a[b,:,u,j].float().clamp_min(1e-12).log().mean())
            if mode=='B-ov':
                def op(z):return self.o(merge(a@self.values(z)))
                y=poly(op,t,r)
            elif mode=='B-MLP':
                z=v
                for _ in range(r):z=.5*z+.5*(a@self.extra(z))
                f=z
            elif mode not in ('V0','L','V0+','extra'):f=poly(lambda z:a@z,v,r)
            else:f=a@v
        if mode!='B-ov':
            if mode=='extra':f=self.extra(f)
            y=self.o(merge(f))
        x=x+y
        return x+self.ff(self.ln2(x))
def layer_cost(d,n):return 11*n*d*d+2*n*n*d
def model_size(cfg):
    d=cfg['dim'];n=cfg['length'];b=cfg['blocks']
    # r=8 reference for the two changed blocks. Round to the closest whole block.
    return b+max(1,round(14*n*n*d/layer_cost(d,n))) if cfg['method']=='V0+' else b
class Net(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.task=task=cfg['task'];self.cfg=cfg;d=cfg['dim'];method=cfg['method']
        self.causal=task not in MAZE
        self.emb=nn.Linear(8,d) if task=='nodes' else nn.Embedding(1024 if task=="clutrr" else 512,d)
        self.pos=nn.Embedding(1152,d)
        self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,CLASSES[task])
        self.register_buffer('triangle',torch.ones(1152,1152,dtype=torch.bool).tril(),persistent=False)
        if task!='nodes':nn.init.normal_(self.emb.weight,std=.02)
        nn.init.normal_(self.pos.weight,std=.01)
        self.blocks=nn.ModuleList(Block(d) for _ in range(model_size(cfg)))
        for b in self.blocks[2:4]:
            b.mode=method
            if method in ('B-MLP','extra'):b.extra=ff(d//8)
            if method=='T':b.beta=nn.Parameter(torch.full((8,),math.log(2.)))
    def forward(self,x,src=None,legal=None,r=1,loops=1,observe=None):
        n=x.size(1);b=x.size(0)
        end=self.cfg['length'] if self.cfg.get('padding')=='compact' else n
        z=self.emb(x)+self.pos.weight[end-n:end]
        mask=None
        if self.cfg.get('padding')=='masked':
            mask=self.triangle[:n,:n][None,None,:,:] & ((x!=0)[:,None,None,:] | torch.eye(n,device=x.device,dtype=torch.bool)[None,None])
        if self.task=='nodes':mask=legal[:,None]
        elif self.task=='masked':
            mask=torch.ones(b,1,n,n,dtype=torch.bool,device=x.device)
            inter=legal.gather(2,src[:,None].expand(-1,64,-1))
            mask[:,0,-64:,-64:]=legal
            mask[:,0,-64:,11:516:8]=inter
            mask[:,0,11:516:8,-64:]=inter.transpose(1,2)
            mask[:,0,11:516:8,11:516:8]=inter.gather(1,src[:,:,None].expand(-1,-1,64))
        opts=dict(observe=observe,r=r,mask=mask,causal=self.causal,triangle=self.triangle[:n,:n],aux=[],valid=n)
        if self.blocks[2].mode in ('oracle','oracle_causal'):
            # Ideal routing diagnostic only. Both orders may use all assignments.
            row,col=((x==2)|(x==3)).nonzero(as_tuple=True)
            index=torch.full((b,512),-1,device=x.device,dtype=torch.long)
            index[row,x[row,col-1].long()]=col+1
            targets=index.gather(1,x.long())
            pos=torch.arange(n,device=x.device)[None,:]
            valid=targets>=0
            if self.blocks[2].mode=='oracle_causal':valid=valid & (targets<=pos)
            opts['ptr']=torch.where(valid,targets,pos)
        if self.cfg['method']=='O':
            idx=torch.arange(b,device=x.device)
            refs=(x==3).nonzero()
            bi,op=refs.unbind(-1)
            # Supervise query -> source and earlier sources reachable under causality.
            parent=x[bi,op+1]
            dest=torch.where((x[bi]==parent[:,None])&(torch.arange(n,device=x.device)[None,:]<op[:,None])&((x[bi].roll(-1,1)==3)|(x[bi].roll(-1,1)==2)),torch.arange(n,device=x.device),-100).amax(1)+2
            ok=dest>=0
            opts['edges']=(torch.cat([idx,bi[ok]]),torch.cat([idx*0+n-2,op[ok]+1]),torch.cat([src,dest[ok]]))
        order=[0,1]+[2,3]*loops+list(range(4,len(self.blocks)))
        for i in order:z=self.blocks[i](z,opts,i)
        count=64 if not self.causal else 1
        return self.head(self.norm(z[:,-count:])).float(),sum(opts['aux'])
def convert(batch,device='cuda'):
    return tuple(None if t is None else torch.as_tensor(t,device=device) for t in batch)
def unit():
    torch.set_num_threads(2);torch.manual_seed(77)
    from data22 import make_text
    cfg=dict(task='vt',dim=256,blocks=4,length=544,method='V0')
    x,y,s,m=convert(make_text('vt',2,43,'direct',4,64),'cpu')
    base=Net(cfg)
    v=base(x,s,m)[0]
    for mode in ('B-lin','B-ov','B-MLP','L','T','E','H','O','extra','no_sink','top4','mixture','oracle'):
        a=Net(dict(cfg,method=mode));a.load_state_dict(base.state_dict(),strict=False)
        if mode in ('B-lin','B-ov','L'):
            torch.testing.assert_close(a(x,s,m,r=1)[0],v,atol=2e-5,rtol=1e-4)
        z,h=a(x,s,m,r=4,loops=2 if mode=='L' else 1);(z.sum()+h).backward()
        assert all(w.grad is None or torch.isfinite(w.grad).all() for w in a.parameters())
        print(mode,'pass',flush=True)
if __name__=='__main__':unit()
