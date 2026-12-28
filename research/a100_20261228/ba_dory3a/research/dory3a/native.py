"""Pinned Dory2 forward methods and GDP kernels. No vLLM server, CUDA graphs or sampling."""
import ast, dataclasses, hashlib, math, sys, types
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch import nn
from torch.nn import functional as F

BASE=Path('upstream')
PIN={
    'models':'7a8328165f132d58cc50d588ecf9f3bd95b6caba3f2dce60731b28ac9a8c936a',
    'gdp':'038f770081e283b3385e8cb0a90d0075c67076ece2daf4a51b13ed177c95178d',
    'gated_delta_product':'3c9f7fe2ed5f05f064f3d44f3cbee36cba7adaa1150921bac6b66be4254951c5',
    'gdp_chunk_prefill':'7df5148281bfc88d5e87f289964db2ceaac35679adcbf8a5e2a9b449c348634c'
}
def verified(name):
    f=BASE/(name+'.py')
    data=f.read_bytes()
    if hashlib.sha256(data).hexdigest()!=PIN[name]:raise RuntimeError('invalid upstream revision '+name)
    return data.decode()

def reference():
    # Keep upstream forward methods unchanged. Supply TP=1 projections and dense
    # single-prefill attention in place of server-specific constructors and KV allocators.
    tree=ast.parse(verified('models'))
    funcs={'_sinusoidal_embedding','loop_table_row','_pack_sublayer','_pack_seam','_unpack_sublayer','_unpack_seam'}
    classes={'Dory2'+x for x in ('SublayerVectors','SeamVectors','LoopTables')}
    methods={'forward','modulate','entry','exit','vectors','_run','build_loop_tables'}
    body=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in funcs:body.append(node)
        if not isinstance(node,ast.ClassDef):continue
        if node.name in classes:
            body.append(node);continue
        if node.name not in {'Dory2'+x for x in ('LoopConditioner','LoopConditioning','LoopSeam','StateUpdate',
                'Attention','MLP','DecoderLayer','InputBlock','Loop','OutputBlock','Model')}:continue
        for f in node.body:
            if isinstance(f,ast.FunctionDef) and f.name in methods:
                f.name=node.name[5:]+'_'+f.name
                f.decorator_list=[]
                body.append(f)
    scope=dict(torch=torch,nn=nn,F=F,math=math,dataclass=dataclasses.dataclass)
    exec(compile(ast.Module(body=body,type_ignores=[]),'upstream/models.py','exec',
                 flags=__import__('__future__').annotations.compiler_flag),scope)
    return NS(**scope)

R=reference()

def kernel(name):
    # Limit external code to the checksum-pinned operator files, retaining the line
    # numbers and source so Triton JIT can find the decorated functions.
    import triton
    import triton.language as tl
    import triton.language.extra.cuda.libdevice
    tree=ast.parse(verified(name))
    tree.body=[x for x in tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
    f=str((BASE/(name+'.py')).resolve())
    m=types.ModuleType('dory3a_'+name)
    m.__file__=f
    m.__dict__.update(torch=torch,tl=tl,triton=triton,NULL_BLOCK_ID=0)
    sys.modules[m.__name__]=m
    exec(compile(tree,f,'exec'),m.__dict__)
    return m

def cpu_gdp(c,b,a,alog,dt,B,S):
    # Independent serial state update used only in CPU tests on small prefixes.
    c=c.view(B,S,-1).float()
    v,k,q=c.split((9216,1536,512),-1)
    v=v.reshape(B,S,3,96,32)
    def unit(x):
        return x*(x.square().sum(-1,True)+1e-6).rsqrt()
    k=unit(k.reshape(B,S,3,8,64)).repeat_interleave(12,3)
    q=unit(q.reshape(B,S,8,64)).repeat_interleave(12,2)*.125
    gate=(-alog.float().exp()*F.softplus(a.float().view(B,S,96)+dt.float())).exp()
    beta=b.float().view(B,S,3,96).sigmoid()
    state=c.new_zeros(B,96,32,64)
    out=[]
    for t in range(S):
        state=state*gate[:,t,:,None,None]
        for j in range(3):
            key=k[:,t,j]
            diff=v[:,t,j]-(state*key.unsqueeze(2)).sum(-1)
            state=state+(beta[:,t,j].unsqueeze(-1)*diff).unsqueeze(-1)*key.unsqueeze(2)
        out.append((state*q[:,t].unsqueeze(2)).sum(-1))
    return torch.stack(out,1).reshape(B*S,3072).to(b.dtype)

class GdpOps:
    def __init__(self,device):
        self.dev=device
        self.indices={}
        self.backend='cpu'
        if device=='cuda':
            self.fused=kernel('gated_delta_product')
            self.chunk=kernel('gdp_chunk_prefill')
            self.backend='chunk'
    def metadata(self,B,T):
        if (B,T) not in self.indices:
            def ar(n):return torch.arange(n,dtype=torch.int32,device=self.dev)
            count=(3*T+63)//64
            cu=ar(B+1)*T
            seq=ar(B)+1
            empty=torch.zeros(B,dtype=torch.bool,device=self.dev)
            ix=torch.stack([ar(B).repeat_interleave(count),ar(count).repeat(B)],1)
            self.indices[B,T]=(cu,seq,empty,(3*cu,ix,ar(B+1)*count))
        return self.indices[B,T]
    def __call__(self,x,w,B,T):
        z,c,b,a=F.linear(x,w['packed']).split((3072,11264,288,96),-1)
        # One independent causal convolution per sequence, zero initial history.
        c=c.reshape(B,T,-1).transpose(1,2)
        c=F.silu(F.conv1d(c,w['conv1d.weight'],padding=3,groups=11264)[:,:,:T])
        c=c.transpose(1,2).contiguous().view(B*T,-1)
        args=c,b,a,w['A_log'],w['dt_bias']
        if self.dev=='cpu':
            y=cpu_gdp(*args,B,T)
            gated=y.float()*F.silu(z.float())
            g=gated.view(B*T,8,384)
            y=(g*(g.square().mean(-1,True)+1e-5).rsqrt()).reshape(B*T,3072)
            norm=(y*w['norm.weight']).to(x.dtype)
        else:
            cu,seq,empty,metadata=self.metadata(B,T)
            state=x.new_empty((B+1,96,32,64))
            if self.backend=='chunk':
                try:
                    y=self.chunk.gdp_chunk_prefill(*args,state,cu,seq,empty,num_householder=3,
                        num_heads=96,num_groups=8,head_k_dim=64,head_v_dim=32,chunk_metadata=metadata)
                except Exception as e:
                    # Only allow compile fallback before the parity tests start.
                    if getattr(self,'locked',False) or isinstance(e,torch.cuda.OutOfMemoryError):raise
                    print('Chunk compiler unavailable, switching to upstream serial GDP',repr(e)[:400],flush=True)
                    self.backend='serial'
            if self.backend=='serial':
                y=x.new_empty(B*T,96,32)
                self.fused.fused_recurrent_gated_delta_product(*args,state.zero_(),y,num_householder=3,
                    num_groups=8,num_heads=96,state_dim=64,head_dim=32,ssm_state_indices=seq[:,None].expand(B,T),cu_seqlens=cu)
            norm=x.new_empty(B*T,3072)
            self.fused.gated_group_rms_norm(y.view(B*T,-1),z,w['norm.weight'],norm,1e-5,384)
        return F.linear(norm,w['out_proj.weight'])
