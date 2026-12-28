"""Stateful positive-hop propagation. Oracle diagnostics only."""
import torch
from torch import nn
from torch.nn import functional as F
def normalize(raw):
    a=raw.sigmoid()
    return a/a.sum((0,2),keepdim=True).clamp_min(1.)
def step(z,ptr,tau):
    idx=torch.arange(len(z),device=z.device)[:,None]
    return sum(tau[k]@z[idx,p] for k,p in enumerate(ptr))
def kron(v,ptr,tau,r):
    z=torch.zeros((*v.shape[:2],tau.shape[-1],v.size(-1)),device=v.device,dtype=v.dtype)
    z[:,:,-1]=v
    u=0.
    for _ in range(r):
        t=step(z,ptr,tau)
        z,u=(z+t)*.5,(u+t)*.5
    return u/(1.-2.**-r)
def relations(left,q,causal):
    identity=torch.arange(left.size(1),device=left.device).expand_as(left)
    p=torch.where(left<=identity,left,identity) if causal else left
    rq=identity.clone();rq[:,q]=p[:,q]
    rc=p.clone();rc[:,q]=q
    return [rq,rc]
class Machine(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.raw=nn.Parameter(torch.randn(2,2,2)*.05)
        self.start=nn.Linear(width,2,bias=False)
    def forward(self,v,ptr,r,h):
        u=self.start(h.float()).softmax(-1)
        return (u[...,None]*kron(v.float(),ptr,normalize(self.raw),r)).sum(-2)
def tests():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        v=torch.randn(1,6,4,dtype=torch.double)
        p=[torch.tensor([[2,1,1,0,4,0]]),torch.tensor([[0,5,4,2,3,5]])]
        a=[F.one_hot(x[0],6).double()for x in p]
        t=normalize(torch.randn(2,2,2,dtype=torch.double))
        assert (t.sum((0,2))<=1.00000001).all()
        m=sum(torch.kron(b,y.contiguous())for b,y in zip(a,t))
        for r in (1,2,7):
            eye=torch.eye(12,dtype=v.dtype)
            ref=(torch.linalg.matrix_power(eye+m,r)-eye)/(2**r-1)
            y=torch.zeros(6,2,4,dtype=v.dtype);y[:,1]=v[0]
            torch.testing.assert_close(kron(v,p,t,r)[0],(ref@y.flatten(0,1)).reshape_as(y))
            mix=sum(a)/2;eye=torch.eye(6,dtype=v.dtype)
            ref=(torch.linalg.matrix_power(eye+mix,r)-eye)/(2**r-1)
            torch.testing.assert_close(kron(v,p,torch.full((2,1,1),.5,dtype=v.dtype),r)[0,:,0],ref@v[0])
        # Anya -> mother -> Oleg. Reverse order gives a different endpoint.
        fam=[torch.tensor([[1,1,2,3]]),torch.tensor([[3,2,2,3]])]
        t=torch.tensor([[[0.,1.],[0.,0.]],[[0.,0.],[0.,1.]]])
        z=torch.zeros(1,4,2,4);z[0,:,1]=torch.eye(4)
        torch.testing.assert_close(step(step(z,fam,t),fam,t)[0,0,0],torch.tensor([0.,0.,1.,0.]))
        h=Machine(3);h(v.float(),p,3,torch.randn(1,6,3)).square().sum().backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0 for w in h.parameters())
    print('Kron CPU: explicit matrix, one state, family, gradients OK')
if __name__=='__main__':tests()
