from interventions import *
from transformers import AutoConfig
torch.manual_seed(11);torch.set_num_threads(2)
data=VT()
candidate=VT('weights/17b')
for d in DS:
    b=pack(data,d);q=pack(candidate,d)
    assert all(np.array_equal(b[k],q[k]) for k in ('y','ptr','q','chain'))
    for i in range(0,512,2):
        path=b['chain'][i]
        assert path[-1]>path[-2] and all(path[1:-1]<path[:-2])
print('11 depths aligned')
for r in [1,2,8,64]:
    p=torch.randint(8,(3,8));v=torch.randn(3,8,4)
    for noise in (0.,.15):
        a=F.one_hot(p,8).float()*(1-noise)+noise*torch.ones(8,8).tril()/torch.arange(1,9)[:,None]
        y=sparse(v,p,r,noise)
        expected=(torch.linalg.matrix_power(torch.eye(8)+a.double(),r)-torch.eye(8))/(2.**r-1.)@v.double()
        torch.testing.assert_close(y,expected.float(),atol=1e-5,rtol=1e-5)
print('sparse noisy polynomial ok')
for size in ('2b','17b'):
    c=AutoConfig.from_pretrained('pretrained' if size=='2b' else 'weights/17b',local_files_only=True)
    c=getattr(c,'text_config',c);c.num_hidden_layers=1;c.layer_types=['full_attention']
    c._attn_implementation='eager';c.vocab_size=1024;c.intermediate_size=384;c.hidden_size=256;c.num_attention_heads=4;c.num_key_value_heads=2
    if size=='17b':
        from transformers.models.qwen3 import modeling_qwen3 as q3
        q3.eager_attention_forward=patch(q3.eager_attention_forward)
        cls=q3.Qwen3ForCausalLM
    else:
        hf.eager_attention_forward=patch(original);cls=hf.Qwen3_5ForCausalLM
    m=cls(c).requires_grad_(False)
    params=prev.adapters(m,size)
    x=torch.arange(14).reshape(2,7);X.custom=None
    z=m(input_ids=x,use_cache=False).logits
    X.heads={0:[1,3]};X.ptr=torch.randint(7,(2,7));X.custom=intervene
    for kind in ('oracle','learned'):
        X.op=dict(kind=kind,r=8,top=1,sink=False,alpha=0.)
        y=m(input_ids=x,use_cache=False).logits
        torch.testing.assert_close(z,y,atol=0.,rtol=0.)
        X.op['alpha']=.5
        y=m(input_ids=x,use_cache=False).logits
        y.square().mean().backward()
        assert any(p.grad is not None and p.grad.norm()>0 for p in params.values())
    print(size,'identity gradients ok')
