"""Prespecified held-out controls on graph edits, depth and fact position."""
from collections import defaultdict
import json
import random
import re
from prepare import CODE, fingerprint, token_ids
from common import rows,read
rng=random.Random(74101)
def write(task,items):
    dst=CODE/'diagnostic_data';dst.mkdir(exist_ok=True)
    words=read(CODE/'datasets'/task/'vocab.json');ids={w:i for i,w in enumerate(words)}
    with (dst/(task+'.jsonl')).open('w') as f:
        for i,row in enumerate(items):
            row['id']=fingerprint([row['prompt'],row['answer'],i])
            row['meta']['input_tokens']=1+len(token_ids(row['prompt'],ids))
            f.write(json.dumps(row)+'\n')

def main():
    test=rows(CODE/'datasets/metaqa/test.jsonl');sub=[]
    for row in test:
        m=row['meta'];answer=row['answer'].split()
        if m['topology']!='dense' or not m['anonymous']:continue
        support=m['support_sentences']; original=answer[0]
        parts=row['prompt'].split(' . ')
        k=next((k for k in support if original in parts[k].split()),None)
        if k is None:continue
        available=sorted(set(re.findall(r'v\d{3}',row['prompt']))-set(answer)-set(re.findall(r'v\d{3}',' '.join(parts[16:]))))
        if not available:continue
        new=rng.choice(available); edited=parts.copy()
        edited[k]=re.sub(r'\b'+original+r'\b',new,edited[k],count=1)
        if edited[k]==parts[k]:continue
        pair='meta-'+row['id'];m=dict(m,topology='one_edge_edit',pair=pair)
        a=dict(row,meta=m);b=dict(row,meta=m,prompt=' . '.join(edited),answer=' '.join(sorted([new]+answer[1:])))
        # Save the actual edited graph in alias space, also for the original.
        def anon_edges(ss):
            result=[]
            for sent in ss[:16]:
                toks=sent.split();result.append([toks[0],' '.join(toks[1:-1]),toks[-1]])
            return result
        a['graph']=anon_edges(parts);b['graph']=anon_edges(edited)
        assert sum(u!=v for u,v in zip(a['graph'],b['graph']))==1
        query_ids=re.findall(r'v\d{3}',' '.join(parts[16:]));anchor=query_ids[0];filtered=[]
        edge=a['graph'][k];direct=edge[0]==anchor;rel=edge[1]
        for v in (a,b):
            ans={t if direct else s for s,e,t in v['graph'] if e==rel and (s if direct else t)==anchor}
            assert ans==set(v['answer'].split())
        sub.extend([a,b])
    write('metaqa',sub)
    tests=rows(CODE/'datasets/vt_dag/test.jsonl');rng.shuffle(tests);sub=[]
    for x in tests[:80]:
        pre=x['prompt'].rsplit('Question value',1)[0]
        for name,d,color in x['meta']['other_queries']:
            if d not in (1,2,4,8,16,32):continue
            stem=pre+f'Question value {name} ? Answer :'
            sub.append(dict(x,prompt=stem,answer=color,meta=dict(x['meta'],topology='same_context_depth',depth=d,group=x['id'])))
    write('vt_dag',sub)
    tests=rows(CODE/'datasets/drar/test.jsonl');rng.shuffle(tests);sub=[]
    for x in tests[:96]:
        if x['meta']['input_tokens']>1024:continue
        pre,q=x['prompt'].rsplit('Question ',1);facts=[s.strip()+' .' for s in pre.strip().split('.') if s.strip()]
        idx=x['meta']['support_sentences'][0];target=facts.pop(idx)
        for k,pos in [('first',0),('middle',len(facts)//2),('last',len(facts))]:
            seq=facts[:];seq.insert(pos,target)
            sub.append(dict(x,prompt=' '.join(seq)+' Question '+q, meta=dict(x['meta'],topology='fact_'+k,group=x['id'],support_sentences=[pos],support_positions=[pos*4])))
    write('drar',sub)
    for task in ('simplelogic','metaqa'):
        rows0=rows(CODE/'datasets'/task/'test.jsonl')
        vocab=read(CODE/'datasets'/task/'vocab.json');ids={w:i for i,w in enumerate(vocab)}
        cap=max(x['meta']['input_tokens'] for x in rows0)
        existing=rows(CODE/'diagnostic_data/metaqa.jsonl') if task=='metaqa' else []
        for x in rows0:
            n=cap-x['meta']['input_tokens']
            m=dict(x['meta'],topology='fixed_length_'+x['meta']['topology'],matched_input_tokens=cap,
                   support_positions=[z+n for z in x['meta']['support_positions']])
            y=dict(x,meta=m,prompt='. '*n+x['prompt'])
            assert 1+len(token_ids(y['prompt'],ids))==cap
            existing.append(y)
        write(task,existing)
    from benchmarks import SRC
    natural=[]
    for length in ('0k','1k'):
        for i,x in enumerate(read(SRC/f'babilong_{length}.json')):
            m=dict(topology='official_all_'+length,depth=1,branches=1,ood=True,
                   relation_types=1,source_index=i,support_positions=[])
            natural.append(dict(prompt=x['input']+' '+x['question'].strip()+' Answer :',answer=x['target'],meta=m,graph=[]))
    write('qa5',natural)
if __name__=='__main__':main()
