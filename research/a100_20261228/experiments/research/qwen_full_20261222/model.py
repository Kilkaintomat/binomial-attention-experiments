from types import SimpleNamespace
import torch
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

original=hf.eager_attention_forward

def polynomial(a,v,r,first=None):
    if r==1:return a@v if first is None else first
    z=v
    u=0.
    for i in range(r):
        t=first if i==0 and first is not None else a@z
        z,u=(z+t)*.5,(u+t)*.5
    return u/(1.-2.**-r)

def attention(module,query,key,value,attention_mask,scaling=None,dropout=0.,**kw):
    state=getattr(module,'transport',None)
    if state is None:
        return original(module,query,key,value,attention_mask,scaling=scaling,dropout=dropout,**kw)
    assert dropout==0.
    k=hf.repeat_kv(key,module.num_key_value_groups)
    v=hf.repeat_kv(value,module.num_key_value_groups)
    scores=(query@k.transpose(-1,-2))*scaling
    assert attention_mask is not None and scores.shape[-1]==scores.shape[-2]
    scores=scores+attention_mask[:,:,:,:k.shape[-2]]
    if state.legal is not None:
        records,read=state.legal
        n=read.shape[1]
        # All facts precede the readout. Restrict its links to fact summaries and to other query positions.
        scores[:,:,-n:,11:4+8*n:8].masked_fill_(~records[:,None],-torch.inf)
        scores[:,:,-n:,-n:].masked_fill_(~read[:,None],-torch.inf)
    a=scores.float().softmax(-1).to(query.dtype)
    if state.observe is not None:state.observe(module.layer_idx,a.detach())
    y=a@v
    if state.r>1:
        if state.heads is None:
            y=polynomial(a,v,state.r,y)
        else:
            # One selected head per modified layer. Do not mix or change other heads.
            h=state.heads[module.layer_idx]
            part=slice(h,h+1)
            base=y[:,part]
            delta=polynomial(a[:,part],v[:,part],state.r,base)-base
            out=base+state.alpha.to(delta.dtype)*delta
            y=torch.cat((y[:,:h],out,y[:,h+1:]),dim=1)
    return y.transpose(1,2).contiguous(),a

def bind(body,r=1,selected=None,alpha=None,observe=None):
    states={}
    for i,b in enumerate(body.layers):
        if not hasattr(b,'self_attn'):continue
        if selected is not None and i not in selected:
            b.self_attn.transport=None
            continue
        st=SimpleNamespace(legal=None,observe=observe,r=r,heads=selected,alpha=alpha)
        b.self_attn.transport=st
        states[i]=st
    assert states
    return states

hf.eager_attention_forward=attention

class Small(nn.Module):
    def __init__(self,nclasses,r=1,scope='both'):
        super().__init__()
        cfg=Qwen3_5TextConfig(
            vocab_size=1024,hidden_size=128,intermediate_size=384,num_hidden_layers=8,
            num_attention_heads=4,num_key_value_heads=2,head_dim=32,
            linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=32,linear_value_head_dim=32,
            max_position_embeddings=4096,use_cache=False,attention_dropout=0.,
            layer_types=(['linear_attention']*3+['full_attention'])*2,
            rope_parameters={'rope_type':'default','rope_theta':1e6,'partial_rotary_factor':0.25,'mrope_section':[2,1,1]})
        cfg._attn_implementation='eager'
        self.body=hf.Qwen3_5TextModel(cfg)
        self.states=bind(self.body,r)
        assert list(self.states)==[3,7]
        if scope=='last':self.states[3].r=1
        self.classifier=nn.Linear(128,nclasses,bias=False)
    def forward(self,x,n=1,legal=None):
        for state in self.states.values():state.legal=legal
        result=self.body(input_ids=x,use_cache=False).last_hidden_state
        return self.classifier(result[:,-n:]).float()

def check():
    torch.manual_seed(100)
    a=torch.randn(2,7,7,dtype=torch.float64,device='cuda').tril().softmax(-1)
    v=torch.randn(2,7,5,dtype=a.dtype,device='cuda')
    y=(4*a+6*a@a+4*a@a@a+a@a@a@a)@v/15
    torch.testing.assert_close(y,polynomial(a,v,4),rtol=1e-12,atol=1e-12)
    model=Small(2,1).cuda()
    x=torch.randint(1,180,(2,64),device='cuda')
    def pair():
        model.zero_grad(set_to_none=True)
        y=model(x)
        y.sum().backward()
        return y.detach(),[p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    hf.eager_attention_forward=original
    ref=pair()
    hf.eager_attention_forward=attention
    actual=pair()
    torch.testing.assert_close(ref,actual,atol=1e-6,rtol=1e-5)
    for st in model.states.values():st.r=4
    z=model(x)
    assert torch.isfinite(z).all() and (z-ref[0]).abs().max()>1e-7
    print('PASS polynomial, native logits/gradients, nonzero intervention',sum(p.numel() for p in model.parameters()),list(model.states),flush=True)

if __name__=='__main__':check()
