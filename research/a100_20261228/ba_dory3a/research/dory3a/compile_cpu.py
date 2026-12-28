"""Offline compilation test, targeting sm80 without using any device. Run as standalone process."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch,triton
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction
from triton.backends.compiler import GPUTarget
from native import GdpOps

def offline(self,*args,grid,warmup,**kwargs):
    opts={k:kwargs.pop(k) for k in ('num_warps','num_stages') if k in kwargs}
    values=dict(zip(self.arg_names,args));values.update(kwargs)
    types={torch.float32:'fp32',torch.bfloat16:'bf16',torch.int32:'i32',torch.bool:'i1'}
    sig={};constants={}
    for i,name in enumerate(self.arg_names):
        v=values[name]
        if i in self.constexprs or v is None:constants[name]=v
        elif isinstance(v,torch.Tensor):sig[name]='*'+types[v.dtype]
        elif isinstance(v,float):sig[name]='fp32'
        else:sig[name]='i32'
    src=ASTSource(self,sig,constants=constants)
    binary=triton.compile(src,target=GPUTarget('cuda',80,32),options=opts)
    print(self.__name__,len(binary.asm['cubin']),binary.metadata.shared,flush=True)
    assert binary.metadata.shared<=163840
    return binary

if __name__=='__main__':
    JITFunction.run=offline
    ops=GdpOps('cuda')
    ops.dev='cpu'
    T=64
    def empty(*shape):return torch.empty(shape,dtype=torch.bfloat16)
    args=(empty(T,11264),empty(T,288),empty(T,96),torch.empty(96),empty(96),empty(2,96,32,64))
    cu,seq,zero,meta=ops.metadata(1,T)
    ops.chunk.gdp_chunk_prefill(*args,cu,seq,zero,num_householder=3,num_heads=96,num_groups=8,head_k_dim=64,head_v_dim=32,chunk_metadata=meta)
    ops.fused.gated_group_rms_norm(empty(T,3072),empty(T,3072),empty(3072),empty(T,3072),1e-5,384)
    ops.fused.fused_recurrent_gated_delta_product(*args,empty(T,96,32),num_householder=3,num_heads=96,num_groups=8,state_dim=64,head_dim=32,ssm_state_indices=seq[:,None].expand(1,T),cu_seqlens=cu)
