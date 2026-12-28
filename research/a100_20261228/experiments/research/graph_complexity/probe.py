"""Interventions and attention diagnostics on held-out examples; invoked inside the GPU lease."""
from collections import defaultdict
import random
import sys
import torch
from train import HERE, read, atomic, model_for, Tokens, dataset, evaluate, summary, restore, operator_row, record_jsonl

def question_text(s):
    import re
    # In official QA5 and CLUTRR the question directly follows the last story sentence.
    m=list(re.finditer(r'\b(?:Question|Who|What|Is Alice)\b',s))
    if m:return s[m[-1].start():]
    return s.rsplit(' . ',1)[-1]

@torch.no_grad()
def main(job_id):
    job=next(j for j in read(HERE/'manifest.json')['jobs'] if j['id']==job_id)
    folder=HERE/'runs'/job_id
    target=folder/'probes.json'
    if target.exists():return
    data=HERE/'datasets'/job['task'];tok=Tokens(data/'vocab.json')
    model=model_for(job,tok);restore(folder/'checkpoint_last.pt',model);model.eval()
    test=dataset(data/'test.jsonl',tok);rng=random.Random(452);rng.shuffle(test)
    probes={};capture=[]
    sample=[v for v in test if len(v[0])<=768][:64] or test[:32]
    for mode in ('full','question_only','last_48_tokens','one_random_sentence'):
        modified=[]
        for p,a,row in sample:
            prompt=row['prompt'];q=question_text(prompt)
            if mode=='question_only':x=[1]+tok.encode(q)
            elif mode=='last_48_tokens':x=[1]+p[-48:]
            elif mode=='one_random_sentence':
                import re
                facts=re.split(r'\s*[.;]\s*',prompt[:prompt.rfind(q)])
                seq=[f for f in facts if f.strip()]
                x=[1]+tok.encode((rng.choice(seq)+' . ' if seq else '')+q)
            else:x=p
            modified.append((x,a,row))
        probes[mode]=summary(evaluate(model,modified))
    # Preserve exact raw/output metadata for independent review of the counterfactuals.
    aux=HERE/'diagnostic_data'/(job['task']+'.jsonl')
    if aux.exists():
        rec=evaluate(model,dataset(aux,tok))
        record_jsonl(folder/'diagnostic_predictions.jsonl',rec)
        for tag in {z['meta']['topology'] for z in rec}:
            probes[tag]=summary([z for z in rec if z['meta']['topology']==tag])
        grouped=defaultdict(list)
        for z in rec:
            if 'pair' in z['meta']:grouped[z['meta']['pair']].append(z)
        paired=[g for g in grouped.values() if len(g)==2]
        if paired:probes['auxiliary_counterfactual']={'n_pairs':len(paired),'both_correct':sum(all(z['correct'] for z in g) for g in paired)/len(paired)}
    mods=[(i,l.self_attn) for i,l in enumerate(model.model.layers) if hasattr(l.self_attn,'lt_capture')]
    for pos,(p,a,row) in enumerate(sample[:16]):
        if len(p)>2600 or (len(p)>1024 and pos>=2):continue
        support=row['meta'].get('support_positions',[])
        if not support:continue
        words=row['prompt'].split()
        positions=[1+len(tok.encode(' '.join(words[:k]))) for k in support]
        for _,m in mods:m.lt_capture=True
        model.eval();model(input_ids=torch.tensor([p],device='cuda'),use_cache=False,logits_to_keep=1)
        for i,m in mods:
            m.lt_capture=False;att=m.lt_attention[0].float()
            raw=att[:,-1];eff=operator_row(att,len(p)-1,m.lt_method,m.lt_r)
            entropy=lambda t:float(-(t*t.clamp(min=1e-12).log()).sum(-1).mean())
            capture.append({'id':row['id'],'layer':i,'input_tokens':len(p),'support_anchors':positions,
                   'direct_mass':float(raw[:,positions].sum(-1).mean()),'effective_mass':float(eff[:,positions].sum(-1).mean()),
                   'raw_entropy':entropy(raw),'effective_entropy':entropy(eff)})
            del m.lt_attention
    record_jsonl(folder/'attention_diagnostics.jsonl',capture)
    atomic(target,probes)
if __name__=='__main__':main(sys.argv[1])
