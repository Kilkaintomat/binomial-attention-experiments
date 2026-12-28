import torch, json
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from safetensors import safe_open
from pathlib import Path
tok=AutoTokenizer.from_pretrained('pretrained',local_files_only=True)
print(type(tok),[tok.encode(' '+s,add_special_tokens=False) for s in ['red','blue','gold','green','A','Adam']])
with safe_open(str(next(Path("pretrained").glob('*.safetensors'))),framework='pt',device='cpu') as f:print(f.keys()[:6])
m,info=Qwen3_5ForCausalLM.from_pretrained('pretrained',local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
print(len(m.model.layers),m.config.layer_types,info.keys())
for k in info:print(k,len(info[k]) if info[k] is not None else None,str(info[k])[:150])
