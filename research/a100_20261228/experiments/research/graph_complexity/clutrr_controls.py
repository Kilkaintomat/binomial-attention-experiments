"""Generate new, independently checked CLUTRR contrast sets using the original generator."""
import csv
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import yaml
import numpy as np
from prepare import CODE,fingerprint,token_ids
from benchmarks import kin_store,compose_path,item
from common import atomic,read
from clutrr.generator import generate_rows
from clutrr.args import get_args
from clutrr.relations.templator import TemplatorSynthetic

def evaluate(edges,a,b,gender):
    typed,relations,comp,invert=kin_store()
    graph=defaultdict(list)
    for u,r,v in edges:
        if r not in typed:return {}
        k=typed[r][0]; graph[u].append((v,k))
        if k in invert: graph[v].append((u,invert[k]))
    results=defaultdict(set)
    def walk(v,vis,path):
        if v==b:
            for t in compose_path(path,comp):
                results[relations[t][gender]['rel']].add(len(path))
            return
        for z,k in graph[v]:
            if z not in vis:walk(z,vis|{z},path+[k])
    walk(a,{a},[])
    return results

def main():
    outdir=CODE/'diagnostic_data';outdir.mkdir(exist_ok=True)
    typed,rels,_,_=kin_store()
    upstream=Path(sys.modules['clutrr.generator'].__file__).parent
    questions=yaml.safe_load((upstream/'store/question_store.yaml').read_text())
    store=SimpleNamespace(attribute_store={},attr_names=set(),relations_store=rels,question_store=questions,
                          rules_store=yaml.safe_load((upstream/'store/rules_store.yaml').read_text()))
    generated=[];random.seed(140071);np.random.seed(140071)
    with tempfile.TemporaryDirectory() as tmp:
        dummy=Path(tmp)/'templates'
        dummy.with_suffix('.json').write_text('{}')
        for d in [2,3,4]:
            for mode in ('clean','support','irrelevant','disconnected'):
                args=get_args('--combination_length 1')
                args.template_split=False;args.template_file=str(dummy);args.relation_length=d;args.num_rows=24
                args.noise_attributes=False;args.memory=0;args.noise_support=mode=='support'
                args.noise_irrelevant=mode=='irrelevant';args.noise_disconnected=mode=='disconnected'
                header,data,*_=generate_rows(args,store,'task_aux',split=1)
                for record in data:
                    z=dict(zip(header,record));genders=dict(s.rsplit(':',1) for s in z['genders'].split(','))
                    q=tuple(z['query']);a,b=z['query_edge'];gold=z['target']
                    es=[(u,rel,v) for (u,v),rel in zip(z['story_edges'],z['edge_types'])]
                    if gold not in typed or not es:continue
                    deriv=evaluate(es,a,b,genders[q[1]])
                    if set(deriv)!={gold} or min(deriv[gold])!=d:continue
                    facts=[f.strip()+'.' for f in z['story'].split('.') if f.strip()]
                    row=item(facts,'Question what is ['+q[1]+'] to ['+q[0]+'] ?',gold,es,[],
                             topology='regenerated_'+mode,depth=d,branches=1,ood=False,relation_types=len(set(e[1] for e in es)))
                    row['meta']['source_facts']=len(es);row['meta']['distractors']=len(es)-d
                    generated.append(row)
                    # Additional single-relation edits on the same anonymized role graph.
                    cf=None
                    for j,(u,old,v) in enumerate(es):
                        for replacement,(typ,gen) in typed.items():
                            if gen!=typed[old][1] or replacement==old:continue
                            new=es.copy();new[j]=(u,replacement,v)
                            proof=evaluate(new,a,b,genders[q[1]])
                            if len(proof)==1 and gold not in proof and min(next(iter(proof.values())))==d:
                                cf=(new,next(iter(proof)));break
                        if cf:break
                    if cf:
                        pair=f'kin-{len(generated)}'
                        for graph,answer in [(es,gold),cf]:
                            texts=[f'v{v:03d} is the {rel} of v{u:03d} .' for u,rel,v in graph]
                            extra=item(texts,f'Question what is v{b:03d} to v{a:03d} ?',answer,graph,[],
                                   topology='kin_edge_edit',depth=d,branches=1,ood=True,relation_types=len(set(e[1] for e in graph)),pair=pair)
                            generated.append(extra)
    words=read(CODE/'datasets/clutrr/vocab.json');ids={w:i for i,w in enumerate(words)}
    for row in generated:
        row['id']=fingerprint([row['prompt'],row['answer']]); row['meta']['input_tokens']=1+len(token_ids(row['prompt'],ids))
    with (outdir/'clutrr.jsonl').open('w') as f:
        for x in generated:f.write(json.dumps(x)+'\n')
    print('held-out CLUTRR controls',len(generated),flush=True)

if __name__=='__main__':main()
