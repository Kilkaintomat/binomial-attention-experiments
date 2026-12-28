from big22 import *
import math
for tag in ('2b','17b','4b'):
    cfg=read(fetch(tag)/'config.json')
    model=cfg.get('text_config',cfg)
    idx=read(fetch(tag)/'model.safetensors.index.json')['weight_map']
    print(tag,cfg['architectures'],model['num_hidden_layers'],model['num_attention_heads'],list(idx)[:2])
    assert any('layers.0.' in name for name in idx)
    from transformers import AutoConfig
    c=AutoConfig.from_pretrained(fetch(tag),local_files_only=True)
    c=getattr(c,'text_config',c)
    c.num_hidden_layers=1
    if tag!='17b':c.layer_types=['full_attention']
    c._attn_implementation='eager'
    c.vocab_size=1024;c.intermediate_size=384;c.hidden_size=256;c.num_attention_heads=4;c.num_key_value_heads=2
    if tag=='17b':
        from transformers.models.qwen3 import modeling_qwen3 as q3
        q3.eager_attention_forward=wrap(q3.eager_attention_forward)
        cls=q3.Qwen3ForCausalLM
    else:cls=hf.Qwen3_5ForCausalLM
    m=cls(c).requires_grad_(False)
    params=adapters(m,tag)
    assert params
    cids=torch.arange(14).reshape(2,7)
    C.watch=None;C.active=False;C.heads={}
    x=m(input_ids=cids,use_cache=False).logits
    C.heads={0:[1]};C.alpha=0.
    y=m(input_ids=cids,use_cache=False).logits
    torch.testing.assert_close(x,y,atol=0.,rtol=0.)
    C.alpha=torch.nn.Parameter(torch.tensor(.1))
    z=m(input_ids=cids,use_cache=False).logits
    z.square().mean().backward()
    assert torch.isfinite(C.alpha.grad) and C.alpha.grad!=0
    print('identity and gradient',tag,float(C.alpha.grad))
