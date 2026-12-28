"""Source-backed QA5, MetaQA and CLUTRR adapters; provenance lives in sources.json."""
import ast
import csv
import hashlib
import json
import random
import re
from collections import defaultdict, Counter
from functools import lru_cache
import yaml
from synthetic import CODE, NAMES, item

SRC=CODE/'sources'
EVENT=re.compile(r'\b(Bill|Fred|Jeff|Mary) (?:gave|passed|handed) the (\w+) to (Bill|Fred|Jeff|Mary)\b',re.I)
def qa_key(q):
    for pattern,slots,col in [
            (r'Who did (\w+) give the (\w+) to', [0,1],2),
            (r'Who gave the (\w+) to (\w+)',[1,2],0),
            (r'What did (\w+) give to (\w+)',[0,2],1),
            (r'Who received the (\w+)',[1],2),
            (r'Who gave the (\w+)',[1],0)]:
        m=re.fullmatch(pattern+r'\?',q.strip(),re.I)
        if m: return list(zip(slots,m.groups())),col
    raise ValueError(q)

def qa_solve(q,events):
    filters,col=qa_key(q)
    valid=[(i,e[col]) for i,e in events if all(e[k].lower()==v.lower() for k,v in filters)]
    return valid[-1] if valid else (None,None)

def raw_qa(split):
    p=SRC/('qa5_'+{'train':'train','validation':'valid','test':'test'}[split]+'.txt')
    story=[]; ids=[]; seen=set()
    for line in p.open():
        num,text=line.rstrip().split(' ',1)
        if num=='1': story=[]; ids=[]; key=len(seen)
        if '\t' not in text: story.append(text); ids.append(int(num)); continue
        q,a,sup=text.split('\t')
        if len(sup.split())!=1: continue
        events=[(j,m.groups()) for j,st in enumerate(story) if (m:=EVENT.search(st))]
        target,ans=qa_solve(q,events)
        if ans!=a or ids[target]!=int(sup): continue
        # One question per story for independent benchmark sampling.
        if key in seen: continue
        seen.add(key)
        j=target; edges=[(s,o,t) for _,(s,o,t) in events]
        row=item(story,q.strip(),a,edges,[j],topology='original_babi',depth=1,branches=1,
                 relation_types=1,source_support=int(sup),ood=False)
        row['source_story']=' '.join(story)
        yield row

def qa_control(r,i,split):
    # Counterbalance querying sender, receiver and object using original QA5 templates.
    n=[8,16,24][i//2%3]; dense=i%2; people=r.sample(NAMES,2*n+4)
    objects=r.sample(['object'+str(j) for j in range(64)],n+1)
    pool=people[:5] if dense else people
    ev=[]
    for j in range(n):
        s,t=r.sample(pool,2) if dense else people[2*j:2*j+2]
        ev.append((s,r.choice(objects[:4]) if dense else objects[j],t))
    k=r.randrange(n); fields=list(ev[k]); col=i//6%3
    def question(e):
        s,o,t=e
        return [f'Who gave the {o} to {t}?',f'What did {s} give to {t}?',f'Who did {s} give the {o} to?'][col]
    q=question(fields); expected=fields[col]
    # Force single matching critical event; all competing slots remain in the context.
    fil,_=qa_key(q)
    for j,tup in enumerate(ev):
        if j!=k and all(tup[a]==v for a,v in fil):
            z=list(tup); a=fil[0][0]; z[a]=objects[-1] if a==1 else people[-2];ev[j]=tuple(z)
    def render(events):
        matches=[j for j,t in enumerate(events) if all(t[a]==v for a,v in fil)]
        assert matches==[k]
        idx,ans=qa_solve(q,enumerate(events))
        row=item([f'{s} gave the {o} to {t} .' for s,o,t in events],q,ans,events,[idx],
                 topology='overlap' if dense else 'independent',depth=1,branches=1,relation_types=1,ood=False)
        row['events']=events
        return row
    cf=ev.copy(); z=list(fields); z[col]=objects[-1] if col==1 else people[-1]; cf[k]=tuple(z)
    return render(ev),render(cf)

def babi_external():
    for length in ('0k','1k'):
        for j,x in enumerate(json.loads((SRC/f'babilong_{length}.json').read_text())):
            ev=[(m.start(),m.groups()) for m in EVENT.finditer(x['input'])]
            idx,answer=qa_solve(x['question'],ev)
            if answer is None or answer.lower()!=x['target'].lower(): continue
            row=item([x['input']],x['question'].strip(),x['target'],[v for _,v in ev],[],
                     topology='babilong_'+length,depth=1,branches=1,relation_types=1,ood=True)
            row['meta']['support_char']=idx;row['meta']['official_index']=j
            yield row

@lru_cache(None)
def kin_store():
    rel=yaml.safe_load((SRC/'kin_relations.yaml').read_text())
    gendered={v['rel']:(k,g) for k,forms in rel.items() for g,v in forms.items() if isinstance(v,dict) and 'rel' in v}
    rules=yaml.safe_load((SRC/'kin_rules.yaml').read_text())
    comp=rules['compositional']['family']
    invert={**rules['symmetric']['family'],**rules['inverse-equivalence']['family']}
    invert.update({v:k for k,v in list(invert.items())})
    return gendered,rel,comp,invert

def compose_path(path,comp):
    chart={(i,i+1):{r} for i,r in enumerate(path)}
    for w in range(2,len(path)+1):
        for i in range(len(path)-w+1):
            j=i+w; out=set()
            for k in range(i+1,j):
                for a in chart[i,k]:
                    for b in chart[k,j]:
                        if b in comp.get(a,{}): out.add(comp[a][b])
            chart[i,j]=out
    return chart.get((0,len(path)),set())

def clutrr(split):
    gendered,rels,comp,invert=kin_store()
    for row in csv.DictReader((SRC/f'cl_{split}.csv').open()):
        h=int(row['task_name'].split('.')[-1])
        if h not in [2,3,4,5,6,8,10]:continue
        ee=ast.literal_eval(row['story_edges']); et=ast.literal_eval(row['edge_types'])
        a,b=ast.literal_eval(row['query_edge']); q=ast.literal_eval(row['query'])
        genders=dict(v.rsplit(':',1) for v in row['genders'].split(','))
        if any(z not in gendered for z in et):continue
        graph=defaultdict(list)
        for (u,v),e in zip(ee,et):
            typ=gendered[e][0]; graph[u].append((v,typ))
            if typ in invert: graph[v].append((u,invert[typ]))
        found=defaultdict(set)
        def walk(v,vis,path):
            if v==b:
                for typ in compose_path(path,comp): found[typ].add(len(path))
                return
            for z,k in graph[v]:
                if z not in vis: walk(z,vis|{z},path+[k])
        walk(a,{a},[])
        gold=row['target_text']; typ=gendered.get(gold,(None,None))[0]
        if set(found)!={typ} or min(found[typ])!=h: continue
        if rels[typ][genders[q[1]]]['rel']!=gold: continue
        edges=[(str(u),e,str(v)) for (u,v),e in zip(ee,et)]
        facts=[s.strip()+'.' for s in row['story'].split('.') if s.strip()]
        obj=item(facts,'Question what is ['+q[1]+'] to ['+q[0]+'] ?',gold,edges,list(range(len(facts))),
                 depth=h,branches=1,topology='original_clutrr',relation_types=len(set(et)),ood=h>4,
                 source_id=row['id'],family_key='|'.join(sorted(genders)),pattern=row['f_comb'])
        obj['proof_state']=row['proof_state'];obj['query_edge']=[a,b]
        yield obj

@lru_cache(None)
def movie_kb():
    edges=[]; adj=defaultdict(list); answers=defaultdict(set)
    for line in (SRC/'kb.txt').open():
        v=line.strip().split('|')
        if len(v)!=3:continue
        a,rel,b=v
        for anchor,ret,d in [(a,b,1),(b,a,-1)]:
            adj[anchor].append(len(edges));answers[anchor,rel,d].add(ret)
        edges.append(tuple(v))
    return edges,adj,answers

def partition(x,p):
    return int.from_bytes(hashlib.sha256(x.encode()).digest()[:4],'big')%p

def meta_groups(split,quota,r):
    edges,adj,answers=movie_kb()
    qs=(SRC/('meta_test.txt' if split=='test' else 'meta_train.txt')).read_text().splitlines();r.shuffle(qs)
    used=set();count=0
    for line in qs:
        q,ans=line.split('\t',1); anchor=re.search(r'\[(.*?)\]',q).group(1)
        s=partition(anchor,10)
        if ('train' if s<7 else 'validation' if s==7 else 'test')!=split:continue
        template=q.replace('['+anchor+']','[X]')
        # Disjoint question surface templates in the three partitions.
        bucket=partition(template,10)
        if ('train' if bucket<6 else 'validation' if bucket<8 else 'test')!=split:continue
        gold=set(ans.split('|'))
        if not (1<=len(gold)<=4) or anchor in used:continue
        relations={(rel,d) for j in adj.get(anchor,[]) for a,rel,b in [edges[j]] for d in [1 if a==anchor else -1] if answers[anchor,rel,d]==gold}
        if len(relations)!=1:continue
        rel,d=next(iter(relations));target=sorted({j for j in adj[anchor] if edges[j][1]==rel and (edges[j][0 if d==1 else 2]==anchor)})
        if len(target)!=len(gold):continue
        used.add(anchor)
        near=set(adj[anchor]);near.update(j for g in gold for j in adj[g]); near.difference_update(target)
        near_sorted=sorted(near);r.shuffle(near_sorted)
        rand=r.sample(range(len(edges)),160)
        simple=[];taken={anchor}|gold
        for j in rand:
            a,_,b=edges[j]
            if a not in taken and b not in taken:
                simple.append(j);taken.update([a,b])
                if len(simple)==18:break
        if len(simple)<16: continue
        need=16-len(target)
        def supplement(seq):return list(dict.fromkeys(seq+simple))[:need]
        extras=[simple[:need],supplement(near_sorted[:need//2]),supplement(near_sorted[:need]),
                supplement([j for j in near_sorted+rand if edges[j][1]==rel and j not in target])]
        alias_pool=sorted({v for j in target+sum(extras,[]) for v in (edges[j][0],edges[j][2])})
        aliases=dict(zip(alias_pool,r.sample(NAMES,len(alias_pool))))
        group=[]
        for k,ds in enumerate(extras):
            orders=target+ds;r.shuffle(orders)
            fs=[edges[j] for j in orders]
            answer_nodes={b if d==1 else a for a,z,b in fs if z==rel and (a if d==1 else b)==anchor}
            if answer_nodes!=gold:break
            for anon in (False,True):
                def show(z): return aliases[z] if anon else f'{z} ({aliases[z]})'
                texts=[f'{show(a)} {z.replace("_"," ")} {show(b)} .' for a,z,b in fs]
                prompt=q.replace('['+anchor+']',show(anchor))
                x=item(texts,prompt+' ? Return matching IDs .',' '.join(sorted(aliases[z] for z in gold)),fs,
                       [n for n,j in enumerate(orders) if j in target],topology=['simple','medium','dense','competitors'][k],
                       depth=1,branches=1,relation_types=len(set(z for _,z,_ in fs)),ood=False,anonymous=anon,
                       source_anchor=anchor,answer_set=sorted(gold),source_question=q,matched_group=count)
                group.append(x)
        if len(group)==8:
            yield group;count+=1
            if count>=quota:return
