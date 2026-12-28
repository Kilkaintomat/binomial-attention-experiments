from adapt import *
from transformers import AutoConfig
import adapt,core
torch.manual_seed(11);torch.set_num_threads(2)
data=VT();data.name=list(range(128,672));data.options=[41,42,43,44];data.start=[70];data.query=[71];data.suffix=[72]
data.copy=[73];data.end=[74];data.assign=[75]
def small(tag,seed,checkpoint):
    torch.manual_seed(seed)
    cfg=AutoConfig.from_pretrained('pretrained',local_files_only=True).text_config
    cfg.num_hidden_layers=1;cfg.layer_types=['full_attention'];cfg._attn_implementation='eager'
    cfg.vocab_size=1024;cfg.intermediate_size=384;cfg.hidden_size=256;cfg.num_attention_heads=4;cfg.num_key_value_heads=2
    hf.eager_attention_forward=patch(original)
    m=hf.Qwen3_5ForCausalLM(cfg).requires_grad_(False)
    params=prev.adapters(m,'2b')
    return m,data,params
adapt.load=small;adapt.eoptions=lambda seed:[[0,1],[0,2]]
adapt.perplexity=lambda m:1.
adapt.evaluate=lambda *args,**kw:([dict(acc=.25,order='direct',depth=1)],[])
# Run the same objective with small CPU tensors, without touching any checkpoint.
func=Path('adapt.py').read_text().split('def train(dest,c):')[1].split("if __name__")[0]
exec("def smoke(dest,c):"+func.replace("'cuda'","'cpu'"),adapt.__dict__)
for kind in ['E0','E1','E2','E3']:
    d=Path('smoke')/kind;d.mkdir(exist_ok=True)
    adapt.smoke(d,dict(seed=11,kind=kind,steps=1,alpha=.25,lam=.1))
    print('ok',kind)
