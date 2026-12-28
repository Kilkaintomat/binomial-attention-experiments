"""Maze adapters retain the public encoder's input, positions and per-cell readout."""
import functools
import hashlib
import math
from dataclasses import fields

import numpy as np
import torch
from torch import nn
from transport_reasoning.config import Config
from transport_reasoning.filters import action
from transport_reasoning.models import Block, Encoder

from .diffuser import DiffuserBlock
from .magna import MAGNABlock


def stock_config(raw):
    allowed={field.name for field in fields(Config)}
    if set(raw)-allowed-{'routing','architecture','train_sets','microbatch','protocol_sha256'}:
        raise ValueError('Unknown archived config field')
    return Config(**{k:v for k,v in raw.items() if k in allowed}).validate()


@functools.lru_cache(maxsize=3)
def positional_mask(n):
    if n not in (64,144,256):
        raise ValueError('Unexpected Maze sequence length')
    maximum=1024
    mask=np.zeros((maximum,maximum),bool)
    for start in range(0,maximum-16+1,8):
        mask[start:start+16,start:start+16]=True
    rng=np.random.RandomState(0)
    idx=rng.choice(maximum*maximum,maximum*8,replace=False)
    mask[idx%maximum,idx//maximum]=True
    glob=rng.choice(np.arange(16,maximum),16,replace=False)
    mask[glob,:]=True
    mask[:,glob]=True
    incoming=mask.T[:n,:n].copy()
    assert incoming.shape==(n,n) and incoming.diagonal().all()
    return incoming


class UniformBlock(Block):
    """Learned V and uniform transition over the actual open corridors and self."""
    def __init__(self,c,index):
        super().__init__(c,index)
        with torch.random.fork_rng():
            self.v=nn.Linear(c.width,c.width,bias=False)
        with torch.no_grad():
            self.v.weight.copy_(self.qkv.weight[2*c.width:])
        del self.qkv

    def forward(self,x,mask):
        b,n,d=x.shape
        h=self.c.heads
        v=self.v(self.ln1(x)).reshape(b,n,h,d//h).permute(0,2,1,3)
        weights=mask.to(x.dtype)
        a=(weights/weights.sum(-1,keepdim=True).clamp_min(1))[:,None].expand(-1,h,-1,-1)
        y=action(a,v,self.fixed_coeff)
        x=x+self.out(y.transpose(1,2).reshape(b,n,d))
        return x+self.ff(self.ln2(x))


class MazeMAGNA(MAGNABlock):
    def forward(self,x,mask):
        return super().forward(x,mask,torch.ones_like(mask[:,:,0]))


class MazeDiffuser(DiffuserBlock):
    def forward(self,x,mask):
        return super().forward(x,mask,torch.ones_like(mask[:,:,0]))


def build(method,config):
    model=Encoder(config)
    if method=='F4-uniform':
        model.blocks=nn.ModuleList([UniformBlock(config,i) for i in range(config.layers)])
    elif method in ('MAGNA-graph','Diffuser-seq'):
        blocks=[]
        for i in range(config.layers):
            with torch.random.fork_rng():
                torch.manual_seed(config.seed+1009*(i+1))
                if method=='MAGNA-graph':
                    block=MazeMAGNA(config.width,config.heads,alpha=.15,hops=config.hops)
                else:
                    block=MazeDiffuser(config.width,config.heads,hops=config.hops)
            blocks.append(block)
        model.blocks=nn.ModuleList(blocks)
    elif method not in ('F4-graph','R64-one','F4-seq','F4-mix','F4-pool8'):
        raise ValueError(method)
    return model


def trainable_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def set_horizon(model,method,r):
    if method=='R64-one':
        assert isinstance(r, int) and r > 0
        model.c.recurrent_steps = r
        return
    for block in model.blocks:
        if method=='MAGNA-graph':
            block.hops=r
        elif method=='Diffuser-seq':
            block.attention.self.hops=r
        else:
            coeff=block.fixed_coeff
            original=coeff.new_tensor([math.comb(model.c.hops,s)/(2**model.c.hops-1) for s in range(1,model.c.hops+1)])
            assert torch.equal(coeff,original)
            block.fixed_coeff=coeff.new_tensor([math.comb(r,s)/(2**r-1) for s in range(1,r+1)])
            assert block.fixed_coeff.numel()==r and abs(block.fixed_coeff.double().sum().item()-1)<1e-7


def length_weights(method,r):
    if method=='R64-one':
        return [0.]*r+[1.]
    if method in ('MAGNA-graph','Diffuser-seq'):
        alpha=.15 if method=='MAGNA-graph' else .10
        return [alpha*(1-alpha)**i for i in range(r)]+[(1-alpha)**r]
    return [0.]+[math.comb(r,i)/(2**r-1) for i in range(1,r+1)]
