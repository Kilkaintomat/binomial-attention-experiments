"""Independent polynomial reference for the Maze horizon extension on CPU."""
import hashlib
import math
import numpy as np
import torch
from transport_reasoning.config import Config
from .models import MazeMAGNA, MazeDiffuser, positional_mask
from .restore import ROOT, save


def direct(a,v,alpha,hops):
    eye=torch.eye(a.shape[-1],dtype=a.dtype,device=a.device).expand_as(a)
    transform=sum(alpha*(1-alpha)**s*torch.linalg.matrix_power(a,s) for s in range(hops))
    transform=transform+(1-alpha)**hops*torch.linalg.matrix_power(a,hops)
    assert torch.allclose(transform.sum(-1),eye.sum(-1),atol=1e-12)
    return transform@v


def reference(block,x,mask,r,method):
    b,n,d=x.shape
    h=4
    if method=='MAGNA':
        v=block.fc(block.graph_norm(x)).reshape(b,n,h,d//h)
        head=(v.tanh()*block.attn_h).sum(-1)
        tail=(v.tanh()*block.attn_t).sum(-1)
        logits=block.leaky_relu(tail.transpose(1,2).unsqueeze(-1)+head.transpose(1,2).unsqueeze(-2))
        v=v.transpose(1,2)
        alpha=.15
    else:
        att=block.attention.self
        q,k,v=[proj(x).reshape(b,n,h,d//h).transpose(1,2) for proj in (att.query,att.key,att.value)]
        logits=torch.einsum('bhic,bhjc->bhij',q,k)/math.sqrt(d//h)
        alpha=.1
    a=logits.masked_fill(~mask[:,None],-torch.inf).softmax(-1)
    z=direct(a,v,alpha,r).transpose(1,2).reshape(b,n,d)
    if method=='MAGNA':
        residual=x+block.fc_out(z)
        return residual+block.feed_forward(block.ff_norm(residual))
    attended=block.attention.output(z,x)
    return block.norm(attended+block.output(torch.nn.functional.gelu(block.intermediate(attended))))


def run():
    torch.set_num_threads(1)
    torch.manual_seed(311)
    checks=[]
    mask=torch.eye(7,dtype=torch.bool)[None].clone()
    for i,j in ((1,0),(2,1),(0,2),(4,2),(5,4),(6,5),(3,6)):
        mask[0,i,j]=True
    for method in ('MAGNA','Diffuser'):
        for r in (16,32):
            block=(MazeMAGNA(16,4,hops=r) if method=='MAGNA' else MazeDiffuser(16,4,hops=r)).double().eval()
            x=torch.randn(1,7,16,dtype=torch.float64,requires_grad=True)
            z=block(x,mask)
            expected=reference(block,x,mask,r,method)
            weight=torch.randn_like(z)
            params=(x,*block.parameters())
            left=torch.autograd.grad((z*weight).sum(),params)
            right=torch.autograd.grad((expected*weight).sum(),params)
            diff=float((z-expected).abs().max().detach())
            gerr=max(float((a-b).abs().max()) for a,b in zip(left,right))
            assert diff<1e-10 and gerr<1e-9
            checks.append(dict(method=method,r=r,forward_max=diff,gradient_max=gerr,all_parameter_gradients=True))
    masks={str(n):dict(sha256=hashlib.sha256(positional_mask(n).tobytes()).hexdigest(),
            tokens=n,edges=int(positional_mask(n).sum()),full_rows=int(positional_mask(n).all(1).sum())) for n in (64,144,256)}
    save(ROOT/'environment/backend_check.json',{'extended_dense_vs_direct_matrix_power':checks,'sequence_masks':masks})


if __name__=='__main__':
    run()
