"""Freeze datasets, vocabulary and checksums before looking at model outputs."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
import re
import sys
import statistics
import os
from synthetic import CODE, NAMES, VALUES, drar, vt_dag, logic, variable_tracking, DAGS, FAMILIES, DEPTH
from benchmarks import raw_qa, qa_control, babi_external, clutrr, meta_groups, SRC
from common import atomic, digest

SPLITS=['train','validation','test']
TASKS=['drar','vt_dag','simplelogic','qa5','clutrr','metaqa']
def words(text):
    return re.findall(r"v\d{3}|object\d+|[\w]+|[^\s\w]",text)
def token_ids(text, ids):
    result=[]
    for w in words(text):
        if w in ids: result.append(ids[w])
        else: result.extend(ids[f'<b{x}>'] for x in w.encode())
    return result
def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def original_vt(r,i,split):
    v=variable_tracking(r,1,128,chains=4)
    return dict(prompt=v['prompt'],answer=v['answer'],graph=[],meta=dict(depth=1,branches=1,topology='archived_vt',ood=False))
def build(task,split):
    r=random.Random(900000+SPLITS.index(split)*10000+(['repro']+TASKS).index(task))
    train=split=='train';test=split=='test'
    if task=='repro':
        return [original_vt(r,i,split) for i in range(1024 if train else 128)]
    if task in ('drar','vt_dag','simplelogic'):
        cycle={'drar':6*(9 if test else 6),'vt_dag':6*(9 if test else 6),'simplelogic':4*(7 if test else 6)}[task]
        num=cycle*(max(1,2048//cycle) if train else 8 if test else 3)
        out=[]
        for i in range(num):
            a,b={'drar':drar,'vt_dag':vt_dag,'simplelogic':logic}[task](r,i,split)
            assert a['answer']!=b['answer']
            pair=f'{split}-{i}'
            for z in (a,b):z['meta']['pair']=pair
            out += [a,b]
        return out
    if task=='qa5':
        raw=list(raw_qa(split));r.shuffle(raw);out=raw[:1500 if train else 150]
        for i in range(1000 if train else 128):
            a,b=qa_control(r,i,split); assert a['answer']!=b['answer']
            for row in (a,b):row['meta']['pair']=f'{split}-{i}'
            out.extend([a,b])
        if test: out.extend(babi_external())
        return out
    if task=='clutrr':
        groups=defaultdict(list)
        for row in clutrr(split):groups[row['meta']['depth']].append(row)
        out=[]
        for h,group in sorted(groups.items()):
            r.shuffle(group);out+=group[:1024 if train else 96]
        return out
    if task=='metaqa':
        return [row for group in meta_groups(split,512 if train else 40 if test else 24,r) for row in group]

def make(task):
    path=CODE/'datasets'/task;path.mkdir(parents=True,exist_ok=True)
    if (path/'manifest.json').exists():return
    sets={s:build(task,s) for s in SPLITS}
    # Reserve recurring source graph patterns for exactly one eligible split. This also
    # keeps genuine two-edge kinship cases in the held-out set.
    permitted={}
    source_sets=defaultdict(set)
    if task in ('qa5','clutrr'):
        for split,records in sets.items():
            for row in records:
                g=fingerprint(sorted(map(list,row['graph'])))
                source_sets[g].add(split)
        for g,ss in source_sets.items():
            choices=sorted(ss)
            permitted[g]=choices[int(g[:10],16)%len(choices)]
    seen={};family_seen={};truth_seen={};report={};vocab=Counter()
    for split,records in sets.items():
        clean=[];dropped=0
        for row in records:
            text=fingerprint([row['prompt'],row['answer']])
            graph=fingerprint(sorted([list(e) for e in row['graph']])) if row['graph'] else None
            family=row['meta'].get('family_key') or row.get('source_story')
            # Keep paired views of one graph together. QA5 event-only summaries omit temporal non-transfer facts.
            strict_graph=task in ('drar','vt_dag') and graph
            if (permitted.get(graph,split)!=split or text in seen or (family and family_seen.get(family,split)!=split)
                or (strict_graph and truth_seen.get(graph,split)!=split)):
                dropped+=1;continue
            if family:family_seen[family]=split
            if strict_graph:truth_seen[graph]=split
            seen[text]=split; row['id']=text;clean.append(row)
        if not clean:raise RuntimeError('Empty split '+task+'/'+split)
        sets[split]=clean
        if split=='train':
            for row in clean:vocab.update(words(row['prompt']));vocab.update(words(row['answer']))
        report[split]={'n':len(clean),'excluded_duplicate':dropped}
    dictionary=['<pad>','<bos>','<eos>']+NAMES+VALUES+['<b'+str(i)+'>' for i in range(256)]
    dictionary=list(dict.fromkeys(dictionary+[w for w,_ in vocab.most_common(2200)]))
    ids={w:i for i,w in enumerate(dictionary)}
    atomic(path/'vocab.json',dictionary)
    for split,records in sets.items():
        lens=[];labels=Counter();depths=Counter();surfaces=Counter()
        f=path/(split+'.jsonl')
        with f.open('w') as stream:
            for row in records:
                x=token_ids(row['prompt'],ids);y=token_ids(row['answer'],ids)
                assert y and len(x)+len(y)+2<=4096,(task,split,len(x))
                row['meta']['input_tokens']=len(x)+1;row['meta']['answer_tokens']=len(y)+1
                lens.append(len(x)+1);labels[row['answer']]+=1;depths[row['meta']['depth']]+=1
                surfaces[row['meta']['topology']]+=1
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
        report[split].update(sha256=digest(f),depths=depths,topologies=surfaces,
                          min_tokens=min(lens),median_tokens=statistics.median(lens),max_tokens=max(lens),
                          answer_counts=labels)
    # Empirical train-majority and question-only lookup, always fit on train.
    def key(row):
        return row['prompt'].split('Question')[-1] if 'Question' in row['prompt'] else ' '.join(row['prompt'].split()[-10:])
    train_major=Counter(x['answer'] for x in sets['train']).most_common(1)[0][0]
    lookup=defaultdict(Counter)
    for x in sets['train']:lookup[key(x)][x['answer']]+=1
    test=sets['test'];report['probes']={}
    for mode in ('majority','question_lookup','last_entity'):
        def pred(x):
            if mode=='majority':return train_major
            if mode=='question_lookup':return lookup[key(x)].most_common(1)[0][0] if lookup[key(x)] else train_major
            names=re.findall(r'v\d{3}',x['prompt'])
            return names[-1] if names else train_major
        report['probes'][mode]=sum(pred(x)==x['answer'] for x in test)/len(test)
    atomic(path/'manifest.json',dict(task=task,splits=report,vocab_sha256=digest(path/'vocab.json')))
    print(task,[(s,report[s]['n']) for s in SPLITS],flush=True)

if __name__=='__main__':
    for t in (sys.argv[1:] or ['repro']+TASKS):make(t)
