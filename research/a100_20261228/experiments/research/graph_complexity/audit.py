"""Audit structural overlap and inexpensive shortcut baselines; no fitting on test."""
import hashlib
import math
import random
import re
from collections import Counter,defaultdict
from itertools import chain
from prepare import CODE,TASKS,token_ids,fingerprint,words
from common import read,rows,atomic
def wl(row):
    # A coarse isomorphism invariant. Collisions report shared structure, not proof of data reuse.
    e=row['graph']; nodes={v for a,r,b in e for v in (a,b)}
    labels={v:'0' for v in nodes};fwd=defaultdict(list);rev=defaultdict(list)
    for a,r,b in e:fwd[a].append((r,b));rev[b].append((r,a))
    for _ in range(3):
        labels={v:hashlib.blake2b(repr((labels[v],sorted((r,labels[b]) for r,b in fwd[v]),sorted((r,labels[b]) for r,b in rev[v]))).encode(),digest_size=8).hexdigest() for v in nodes}
    return tuple(sorted(Counter(labels.values()).items()))
def field(row,mode):
    text=row['prompt'];parts=re.split(r'[.;]',text)
    if mode=='question':return re.split(r'\bQuestion\b|\bWho\b|\bWhat\b|\bIs Alice\b',text)[-1].split('Answer')[0].split()[-15:]
    if mode=='local':return words(text)[-32:]
    return words(text)
def nb(train,test,mode):
    # Bernoulli-presence counts in a multinomial NB with a fixed smoothing prior.
    counts=defaultdict(Counter);prior=Counter();vocab=set()
    for row in train:
        y=row['answer'];feat=set(field(row,mode));counts[y].update(feat);prior[y]+=1;vocab.update(feat)
    denom={y:math.log(sum(c.values())+len(vocab)) for y,c in counts.items()}
    offsets={y:math.log(n/len(train)) for y,n in prior.items()}
    # Inverted index only visits classes with an observed feature.
    inv=defaultdict(list)
    for y,c in counts.items():
        for w,n in c.items():inv[w].append((y,math.log1p(n)))
    good=0
    for row in test:
        feat=set(field(row,mode)) & vocab
        scores={y:b-len(feat)*denom[y] for y,b in offsets.items()}
        for w in feat:
            for y,v in inv[w]:scores[y]+=v
        good+=max(scores,key=scores.get)==row['answer']
    return good/len(test)
def main():
    report={}
    for task in TASKS:
        root=CODE/'datasets'/task;train=rows(root/'train.jsonl');test=rows(root/'test.jsonl')
        pts={r['prompt'] for r in train}
        exact=sum(r['prompt'] in pts for r in test)
        # Compare (labelled) graph edges, distinct target anchors and structural families separately.
        graphset={fingerprint(sorted(map(list,r['graph']))) for r in train}
        a={r['meta'].get('source_anchor') for r in train}-{None}
        b={r['meta'].get('source_anchor') for r in test}-{None}
        result=dict(exact_prompt_overlap=exact,exact_labelled_graph_overlap=sum(fingerprint(sorted(map(list,r['graph']))) in graphset for r in test),
                    anchor_overlap=len(a&b),bag_of_words={m:nb(train,test,m) for m in ['question','local','full']})
        if exact:raise ValueError((task,exact))
        if task=='metaqa':assert not a&b
        if task in ('drar','vt_dag'):
            sample=train[:192]; inv={wl(x) for x in sample}
            result['wl_overlap_rate_first192']=sum(wl(x) in inv for x in test[:192])/min(192,len(test))
        report[task]=result
    atomic(CODE/'quality.json',report)
if __name__=='__main__':main()
