from common18 import *
import sys
old=Path('../vt_depth_20261214').resolve()
sys.path.insert(0,str(old.parent/'graph_complexity'))
import train as arch
import torch
from legacy22 import enumerate_old,records
from engine import load,restore
from plan import spec
torch.set_num_threads(1)
summary=[]
for f in enumerate_old():
    root=f.parent
    if root.parent.parent==old:
        task='vt';method=root.name.split('_')[-1];folder=old/'data/vt'
        m,tok=load(spec('scratch','vt',method,11),device='cpu')
        file='train_1to'+root.name[5]+'.jsonl'
    else:
        job=read(root/'config.json')['job'];task=job['task']
        folder=root.parent.parent/'datasets'/task;tok=arch.Tokens(folder/'vocab.json');file='train.jsonl'
        conf=spec('scratch','vt',job['method'],job['seed'])
        conf['r']=job['r']
        m,_=load(conf,device='cpu')
        if job['layers']!=4:
            cfg=m.config;cfg.num_hidden_layers=job['layers']
            m=arch.Qwen3ForCausalLM(cfg)
        m.resize_token_embeddings(len(tok),mean_resizing=False)
    ck=restore(f,m);assert len(ck['weights'])==len(dict(m.named_parameters()))
    del m,ck
    if not any(r[0]==task for r in summary):
        cand=set(tuple(tok.encode(r['answer'])) for r in records(folder/file))
        val=list(records(folder/'validation.jsonl'))
        summary.append((task,len(cand),max(map(len,cand)),len(val),max(len(tok.encode(r['prompt'])) for r in val),sum(tuple(tok.encode(r['answer'])) not in cand for r in val)))
        print(summary[-1])
    print(root.name,'ok',flush=True)
print('verified',len(enumerate_old()))
