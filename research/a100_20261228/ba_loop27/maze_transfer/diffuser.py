"""Diffuser attention backend port, upstream e6ce388a2e80665a62b609627508b91a74b7ca2c.

Incoming-edge softmax is represented by the identical sparse positional mask on
dense PyTorch tensors. This preserves the operator but does not claim DGL sparse
kernel complexity. Alpha=.1 and five PPR steps are hardcoded in upstream too.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class DiffuserSelfAttention(nn.Module):
    def __init__(self,width=128,heads=4,dropout=0.,hops=5):
        super().__init__();self.num_heads=heads;self.head_dim=width//heads;self.embed_dim=width;self.dropout=dropout;self.hops=hops
        self.query=nn.Linear(width,width);self.key=nn.Linear(width,width);self.value=nn.Linear(width,width)
    def forward(self,x,mask,valid):
        b,n,d=x.shape;h=self.num_heads
        q=self.query(x).reshape(b,n,h,d//h).transpose(1,2)/math.sqrt(self.head_dim)
        k=self.key(x).reshape(b,n,h,d//h).transpose(1,2);v=self.value(x).reshape(b,n,h,d//h).transpose(1,2)
        scores=q@k.transpose(-1,-2)
        scores=scores.masked_fill(~(valid[:,:,None]&valid[:,None,:])[:,None],-10000)
        # Non-edges are absent in DGL, not merely assigned the padding score.
        a=F.dropout(scores.masked_fill(~mask[:,None],-torch.inf).softmax(-1),p=self.dropout,training=self.training)
        z=v
        for _ in range(self.hops):z=F.dropout(.9*(a@z)+.1*v,p=self.dropout,training=self.training)
        return z.transpose(1,2).reshape(b,n,d)


class DiffuserSelfOutput(nn.Module):
    def __init__(self,width=128,dropout=0.,eps=1e-5):
        super().__init__();self.dense=nn.Linear(width,width);self.LayerNorm=nn.LayerNorm(width,eps=eps);self.dropout=nn.Dropout(dropout)
    def forward(self,x,residual):return self.LayerNorm(self.dropout(self.dense(x))+residual)


class DiffuserBlock(nn.Module):
    def __init__(self,width=128,heads=4,hops=5):
        super().__init__();self.attention=nn.Module()
        self.attention.self=DiffuserSelfAttention(width,heads,hops=hops);self.attention.output=DiffuserSelfOutput(width)
        self.intermediate=nn.Linear(width,4*width);self.output=nn.Linear(4*width,width);self.norm=nn.LayerNorm(width,eps=1e-5)
        # The upstream pretrained-model wrapper applies initializer_range=.02.
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.normal_(module.weight,mean=0.,std=.02)
                if module.bias is not None:nn.init.zeros_(module.bias)
    def forward(self,x,mask,valid):
        y=self.attention.output(self.attention.self(x,mask,valid),x)
        return self.norm(y+self.output(F.gelu(self.intermediate(y))))*valid[...,None]
