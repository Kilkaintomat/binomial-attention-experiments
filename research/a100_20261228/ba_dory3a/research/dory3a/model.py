"""Dory experiments. Only prefill, no sampling or fitting. Flat token axis outside mixers."""
from pathlib import Path
import functools, json, math, types
from dataclasses import dataclass
from types import SimpleNamespace as NS
import torch
from torch.nn import functional as F
from safetensors import safe_open
from native import R,GdpOps

@dataclass(frozen=True)
class Point:
    family:str
    m:int
    n:int=0
    mode:str=''
    @property
    def k(self):
        if self.family in ('LASTKV','FREEZE'):return self.n or 4
        if self.family=='TAIL-BIN':return self.m+int(self.n>0)
        return self.m+self.n
    @property
    def name(self):
        if self.family.startswith('TAIL'):return f'{self.family}({self.m},{self.n},{self.mode})'
        return f'{self.family}({self.m})'

def grid(short=False):
    base=[Point('FULL',i) for i in range(1,5)]+[Point('LASTKV',4)]+[Point('FREEZE',i) for i in (1,2,3)]
    tails=[Point(f,m,n,v) for m in (2,1) for i in (1,0,2,3)
           for f in ('TAIL-AG','TAIL-A','TAIL-BIN') for n in [2**(i+int(f=='TAIL-BIN'))] for v in ('a','b')]
    return base+([Point('TAIL-A',2,2,'a')] if short else tails)

def norm(x,w):
    return (x.float()*torch.rsqrt(x.float().square().mean(-1,True)+1.e-5)).to(x.dtype)*w

def polynomial(a,v,r):
    y=v
    out=torch.zeros_like(v,dtype=torch.float32)
    for i in range(1,r+1):
        y=a@y
        out.add_(y,alpha=math.comb(r,i)/(2**r-1))
    return out.to(v.dtype)

class Weights:
    def __init__(self,device):
        self.w={}
        for f in sorted(Path('model').glob('*.safetensors')):
            with safe_open(str(f),framework='pt',device='cpu') as sf:
                for key in sf.keys():
                    t=sf.get_tensor(key)
                    self.w[key.removeprefix('model.')]=t.to(device,torch.float32 if device=='cpu' or key.endswith('A_log') else torch.bfloat16)
        assert len(self.w)==len(json.loads(Path('model/model.safetensors.index.json').read_text())['weight_map'])
    def proj(self,key,pair=False):
        w=self.w[key+'.weight']
        b=self.w.get(key+'.bias')
        return (lambda x:(F.linear(x,w,b),None)) if pair else (lambda x:F.linear(x,w,b))
    def rms(self,key):
        return functools.partial(norm,w=self.w[key+'.weight'])

class Layer:
    def __init__(self,net,i):
        self.i=i
        self.net=net
        self.layer_type=net.config.layer_types[i]
        p=f'layers.{i}.'
        w=net.weights
        self.norm=w.rms(p+'norm')
        if i>=14:
            c=NS(**{key:w.proj(p+'loop_conditioning.'+key) for key in
                ('gamma_head','beta_head','gate_head','adapter_gate','up_proj','down_proj')})
            c.modulate=functools.partial(R.LoopConditioning_modulate,c)
            c.vectors=functools.partial(R.LoopConditioning_vectors,c)
            self.loop_conditioning=c
        else:self.loop_conditioning=None
        p+='mixer.'
        if self.layer_type=='mlp':
            mlp=NS(up_proj=w.proj(p+'up_proj',True),down_proj=w.proj(p+'down_proj',True))
            self.mixer=functools.partial(R.MLP_forward,mlp)
        elif self.layer_type=='linear_attention':
            self.gdp={k[len(p):]:v for k,v in w.w.items() if k.startswith(p)}
            keys=[p+role+'_proj.weight' for role in 'zvkqba']
            self.gdp['packed']=torch.cat([w.w.pop(k) for k in keys])
            for k in keys:del self.gdp[k[len(p):]]
            self.mixer=lambda x,idx:net.ops(x,self.gdp,net.B,net.T)
        else:
            qkv=torch.cat([w.w.pop(p+role+'_proj.weight') for role in 'qkv'])
            self.vproj=qkv[4096:]
            self.att=NS(q_size=3072,kv_size=1024,qkv_proj=lambda x:(F.linear(x,qkv),None),
                        stash=None,o_proj=w.proj(p+'o_proj',True),attn=[self.attend])
            self.mixer=functools.partial(R.Attention_forward,self.att)
    def __call__(self,*args):
        return R.DecoderLayer_forward(self,*args)
    def heads(self,x,n):
        return x.view(self.net.B,self.net.T,n,128).transpose(1,2)
    def attend(self,q,k,v):
        net=self.net
        q,k,v=self.heads(q,24),self.heads(k,8),self.heads(v,8)
        # New prompt, one prefill. Store separate per-loop KV slots or overwrite
        # the same slot on every pass of this layer in NVIDIA last_loop mode.
        slot=(self.i,0 if net.lastkv else net.step)
        if slot not in net.kvs:
            net.kvs[slot]=(torch.empty_like(k),torch.empty_like(v))
        kk,vv=net.kvs[slot]
        kk.copy_(k);vv.copy_(v)
        kk=kk.repeat_interleave(3,dim=1);vv=vv.repeat_interleave(3,dim=1)
        if net.capture and self.i in net.att_layers:
            # Tiled reconstruction avoids storing a float32 B x H x 4096 x 4096.
            a=q.new_empty(net.B,24,net.T,net.T)
            for start in range(0,net.T,128):
                stop=min(net.T,start+128)
                raw=(q[:,:,start:stop]@kk.transpose(-2,-1)).float()*(128**-.5)
                raw.masked_fill_(net.mask[start:stop],-torch.inf)
                a[:,:,start:stop]=raw.softmax(-1).to(q.dtype)
            net.frozen[self.i]=a
        z=F.scaled_dot_product_attention(q,kk,vv,is_causal=True)
        return z.transpose(1,2).reshape(-1,3072)
    def move(self,x,a,c=None,r=0):
        z=self.norm(x)
        if c is not None:z=self.loop_conditioning.modulate(z,c)
        v=self.heads(F.linear(z,self.vproj),8).repeat_interleave(3,dim=1)
        y=polynomial(a,v,r) if r else a@v
        y=self.att.o_proj(y.transpose(1,2).reshape(-1,3072))[0]
        return y if c is None else y*c.gate

class Model:
    def __init__(self,device):
        self.device=device
        self.config=NS(**json.loads(Path('model/config.json').read_text()))
        assert self.config.model_type=='dory2' and self.config.n_recurrent_layers==24
        self.att_layers=[i for i in range(14,38) if self.config.layer_types[i]=='full_attention']
        assert self.att_layers==[19,26,33]
        self.ops=GdpOps(device)
        w=self.weights=Weights(device)
        self.layers=[Layer(self,i) for i in range(52)]
        self.embed_tokens=lambda ids:F.embedding(ids,w.w['embed_tokens.weight'])
        self.head=w.proj('lm_head')
        self.norm=w.rms('norm_f')
        self.conditioning=R.Dory2LoopTables(3072,10)
        self.max_loops=10
        cond=torch.nn.Sequential(torch.nn.Linear(512,256),torch.nn.SiLU(),torch.nn.Linear(256,256))
        cond.to(device=device,dtype=w.w['loop_conditioner.mlp.0.weight'].dtype)
        cond.load_state_dict({k.removeprefix('loop_conditioner.mlp.'):v for k,v in w.w.items() if k.startswith('loop_conditioner.mlp.')})
        self.loop_conditioner=functools.partial(R.LoopConditioner_forward,NS(mlp=cond.eval(),cond_dim=256))
        seam=NS(**{k:w.proj('loop_seam.'+k) for k in ('entry_gamma','entry_beta','input_mix','exit_gate')})
        seam.entry_norm=w.rms('loop_seam.entry_norm')
        seam.entry=functools.partial(R.LoopSeam_entry,seam)
        seam.exit=R.LoopSeam_exit
        seam.vectors=functools.partial(R.LoopSeam_vectors,seam)
        self.loop_seam=seam
        self.update=NS(proj=w.proj('state_update.proj',True),base_alpha_raw=w.w['state_update.base_alpha_raw'])
        self.state_update=functools.partial(R.StateUpdate_forward,self.update)
        R.Model_build_loop_tables(self)
        self.cond={}
        for k in range(1,11):
            for t in range(k+1):
                row=R.loop_table_row(k,t)
                tables=self.conditioning
                self.cond[k,t]=(R._unpack_seam(tables.seam_table[row],3072),
                    {i:R._unpack_sublayer(tables.sublayer_tables[i][row],3072) for i in range(14,52)})
        self.input_layers=range(14);self.recurrent_layers=range(14,38);self.output_layers=range(38,52)
        self.cache_indices=[0]*52
    def begin(self,ids,lastkv=False,mask=False):
        self.B,self.T=ids.shape
        self.lastkv=lastkv
        self.step=-1;self.capture=False;self.frozen={};self.kvs={}
        if mask:self.mask=torch.ones(self.T,self.T,device=ids.device,dtype=torch.bool).triu_(1)
        for i in self.att_layers:
            self.layers[i].att.stash=self.weights.w['embed_tokens.weight'].new_zeros(self.B*self.T,2048) if lastkv else None
    def clear(self):
        self.kvs={};self.frozen={};self.capture=False
    def native(self,ids,k,lastkv=False):
        """Unmodified Dory2Model._run, Dory2Loop.forward and output block from the pinned source."""
        self.begin(ids,lastkv)
        flat=ids.flatten()
        self.input_h=self.weights.w['embed_tokens.weight'].new_empty(len(flat),3072)
        self.state=torch.empty_like(self.input_h)
        def loop(t,*args):
            self.step=t;self.loop=t
            return R.Loop_forward(self,*args)
        stages=NS(input_block=functools.partial(R.InputBlock_forward,self),
                  loops=[functools.partial(loop,t) for t in range(k)],
                  output_block=functools.partial(R.OutputBlock_forward,self))
        y=R.Model__run(self,stages,flat,flat,None,torch.full_like(flat,k),k)
        self.clear()
        return y.reshape(self.B,self.T,-1)
    def forward(self,ids,point,probe=None):
        k=point.k
        f,m=point.family,point.m
        assert 1<=k<=10 and m<=k
        self.begin(ids,f=='LASTKV',probe is not None or k>m)
        init=R.InputBlock_forward(self,ids.flatten(),None)
        state=init
        active=torch.ones(ids.numel(),device=ids.device,dtype=torch.bool) if self.lastkv else None
        for t in range(k):
            self.step=t
            self.capture=probe is not None or (t+1==m and k>m)
            tail=t>=m and f.startswith('TAIL')
            residual=tail and point.mode=='b'
            seam,conds=self.cond[k,t]
            start=state+init
            x=state if residual else (self.loop_seam.entry(start,init,seam) if t else start)
            parts={}
            for i in self.recurrent_layers:
                layer=self.layers[i]
                typ=layer.layer_type
                c=None if residual else conds[i]
                if tail and typ!='full_attention' and not (f=='TAIL-AG' and typ=='linear_attention'):continue
                old=x
                if t>=m and i in self.att_layers:
                    v=state if f=='TAIL-BIN' else x
                    x=x+layer.move(v,self.frozen[i],c,point.n if f=='TAIL-BIN' else 0)
                else:
                    x=layer(x,0,c,active)
                if probe is not None:
                    if typ not in parts:parts[typ]=torch.zeros_like(x,dtype=torch.float32)
                    parts[typ].add_(x.float()-old.float())
            nxt=x if residual else self.loop_seam.exit(state,self.state_update(state,x,start),seam)
            if probe is not None:
                beta=(torch.sigmoid(self.update.proj(start)[0])*F.softplus(self.update.base_alpha_raw))*seam.exit_gate
                lin=sum(self.layers[i].move(state,self.frozen[i]).float() for i in self.att_layers)
                probe(t,state,nxt,self.frozen.copy(),lin,{g:v*beta.float() for g,v in parts.items()})
            state=nxt
        _,conds=self.cond[k,k]
        for i in self.output_layers:state=self.layers[i](state,0,conds[i])
        y=self.norm(state).view(self.B,self.T,-1)
        self.clear()
        return y
