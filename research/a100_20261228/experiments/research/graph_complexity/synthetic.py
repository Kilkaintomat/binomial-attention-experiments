"""Generators and symbolic checks for the three synthetic experiments."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import random
import sys

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'language_transport_20261105' / 'code'))
sys.path.insert(0, str(CODE / 'sources'))
from data import NAMES, VALUES, variable_tracking
import simplelogic_original as upstream_logic

REL = 'trusts follows supports knows helps visits teaches calls'.split()
FAMILIES = ['regular','er','small_world','community','bipartite','pairs']
DAGS = ['linear','branched','binary_tree','diamond','lattice','random_dag']
DEPTH = [1,2,3,4,6,8,12,16,32]
NOISE = ['stone','cloud','river','quiet']

def item(facts, question, answer, edges, support, **meta):
    words = []
    pos = []
    for i, sentence in enumerate(facts):
        if i in support:
            pos.append(len(words))
        words.extend(sentence.split())
    n = len(words)
    words += question.split() + ['Answer',':']
    nodes = set()
    incoming, outgoing, neighbors = Counter(), Counter(), defaultdict(set)
    for a, _, b in edges:
        nodes.update([a,b])
        outgoing[a] += 1
        incoming[b] += 1
        neighbors[a].add(b)
        neighbors[b].add(a)
    k = len(nodes)
    def local(v):
        ns = neighbors[v]
        return sum(len(ns & neighbors[j]) for j in ns) / max(1,len(ns)*(len(ns)-1))
    meta.update(nodes=k, edges=len(edges), density=len({(a,b) for a,_,b in edges})/max(1,k*(k-1)),
                clustering=sum(map(local,nodes))/max(1,k), degree_hist=dict(Counter(incoming[x]+outgoing[x] for x in nodes)),
                distractors=len(facts)-len(support), support_positions=pos, support_sentences=list(support),
                distance_words=n-min(pos) if pos else None)
    return dict(prompt=' '.join(words),answer=answer,graph=edges,meta=meta)

def regular_edges(r,n,d,family):
    if family=='pairs':
        return [(i,i+1) for i in range(0,n,2)]
    if family=='er':
        return r.sample([(i,j) for i in range(n) for j in range(n) if i!=j],n*d)
    if family=='bipartite':
        off=r.sample(range(n//2),d)
        ed=[(i,(i//(n//2)^1)*(n//2)+(i+j)%(n//2)) for i in range(n) for j in off]
    elif family=='community':
        size=n//2
        ed=[(i,i//size*size+(i+j)%size) for i in range(n) for j in range(1,d+1)]
    else:
        ed=[(i,(i+j)%n) for i in range(n) for j in range(1,d+1)]
    used=set(ed)
    rate={'regular':10,'small_world':.15,'community':.06,'bipartite':0}[family]
    for _ in range(int(len(ed)*rate)):
        i,j=r.sample(range(len(ed)),2)
        (a,b),(c,e)=ed[i],ed[j]
        if a==e or c==b or (a,e) in used or (c,b) in used: continue
        used.difference_update([ed[i],ed[j]])
        ed[i],ed[j]=(a,e),(c,b)
        used.update([ed[i],ed[j]])
    assert len(used)==n*d and all(i!=j for i,j in used)
    return ed

def drar(r,i,split):
    family=FAMILIES[i%len(FAMILIES)]
    cell=i//len(FAMILIES)
    settings=[(16,1,1),(16,2,4),(32,2,4),(32,4,8),(32,4,2),(64,1,2)]
    if split=='test': settings += [(64,8,8),(128,1,8),(40,16,8)]
    n,d,t=settings[cell%len(settings)]
    if family=='pairs': d=1
    ed=regular_edges(r,n,d,family)
    names=r.sample(NAMES,n)
    # Condition on an unambiguous (source, relation); other keys may be multi-valued.
    out=Counter(a for a,b in ed)
    candidates=[j for j,(a,b) in enumerate(ed) if t>1 or out[a]==1]
    if not candidates: return drar(r,i,split)
    idx=r.choice(candidates); src,dst=ed[idx]; target_rel=r.choice(REL[:t])
    rr=[x for x in REL[:t] if x!=target_rel]
    typed=[(names[a],target_rel if j==idx else r.choice(rr if a==src else REL[:t]),names[b])
           for j,(a,b) in enumerate(ed)]
    r.shuffle(typed)
    idx=next(j for j,(a,k,b) in enumerate(typed) if a==names[src] and k==target_rel)
    alt=r.choice([v for v in names if v not in (names[src],names[dst])])
    q=f'Question who does {names[src]} {target_rel} ?'
    def render(edges):
        answer=[c for a,b,c in edges if (a,b)==(names[src],target_rel)]
        assert len(answer)==1
        row=item([f'{a} {b} {c} .' for a,b,c in edges],q,answer[0],edges,[idx],
                 topology=family,depth=1,branches=1,relation_types=t,requested_degree=d,n_design=n,
                 competitor_facts=sum(a==names[src] or b==target_rel for a,b,c in edges)-1,
                 matched_cell=f'{n}/{len(ed)}/{t}',ood=(n==128 or d>=8))
        return row
    cf=typed.copy(); cf[idx]=(names[src],target_rel,alt)
    return render(typed),render(cf)

def vt_dag(r,i,split):
    topo=DAGS[i%6]; hset=DEPTH if split=='test' else DEPTH[:6]
    h=hset[(i//6)%len(hset)]
    width=4; layers=[r.sample(range(width),width) for _ in range(h+1)]
    names=iter(r.sample(NAMES,width*(h+1)))
    levels=[[next(names) for _ in range(width)] for j in layers]
    colors=r.sample(VALUES,width); assignments=[(a,'=',v) for a,v in zip(levels[0],colors)]
    active={}; foil=[]
    for j in range(1,h+1):
        parent=r.sample(levels[j-1],width)
        if topo=='binary_tree':
            # Two active children per selected parent, plus disjoint alternative roots.
            parent=[x for g in (0,2) for x in [r.choice(levels[j-1][g:g+2])]*2]
        if topo=='branched': parent[1]=parent[0]
        for k,a in enumerate(levels[j]):
            b=parent[k]; active[a]=b; assignments.append((a,'copies',b))
            others=[z for z in levels[j-1] if z!=b]
            if topo=='diamond': other=[parent[k^1]] if parent[k^1]!=b else []
            elif topo=='lattice': other=[levels[j-1][(levels[j-1].index(b)+1)%width]]
            elif topo=='random_dag': other=r.sample(others,r.randint(0,len(others)))
            else: other=[]
            foil += [(a,'ignores',z) for z in other]
    # Shuffle within each causal level; shuffled foil clauses never assign a variable.
    facts=assignments[:width]; r.shuffle(facts)
    for j in range(1,h+1):
        block=[v for v in assignments+foil if v[0] in levels[j]]
        r.shuffle(block); facts+=block
    q=r.choice(levels[-1]); route=[q]
    while route[-1] in active: route.append(active[route[-1]])
    assert len(route)-1==h
    anchor=route[-1]; anchor_i=next(k for k,(a,b,c) in enumerate(facts) if a==anchor and b=='=')
    idx=[k for k,(a,b,c) in enumerate(facts) if a in route and b!='ignores']
    def render(fs):
        env={}
        for a,b,c in fs:
            if b=='=': env[a]=c
            elif b=='copies': env[a]=env[c]
        text=[f'{a} {b} {c} ;' for a,b,c in fs]
        # All topologies and all test depths use the same token count.
        size=2048 if h>8 or split=='test' else 512
        padding=size-6-4*len(fs)
        if padding<0: size=2048; padding=size-6-4*len(fs)
        assert padding>=0
        # Ignore edges and padding are semantically inert.
        text[-1]+=' '+' '.join(r.choices(NOISE,k=padding))
        row=item(text,f'Question value {q} ?',env[q],fs,idx,topology=topo,depth=h,branches=1,
                 relation_types=2,ood=h>8,foil_edges=len(foil))
        row['meta']['other_queries']=[(a,j,env[a]) for j,l in enumerate(levels) for a in l[:1]]
        return row
    state=r.getstate(); original=render(facts); r.setstate(state)
    cf=facts.copy(); cf[anchor_i]=(anchor,'=',r.choice([v for v in VALUES if v not in colors]))
    return original,render(cf)

def closure(rules,facts):
    levels={v:0 for v in facts}
    for _ in range(len(rules)+1):
        old=levels.copy()
        for pre,con in rules:
            if all(p in old for p in pre):
                levels[con]=min(levels.get(con,10**5),1+max(old[p] for p in pre))
        if old==levels: return levels
    raise AssertionError('Closure failed')

def logic(r,i,split):
    depths=[1,2,3,4,6,8]+([12] if split=='test' else [])
    h=depths[(i//4)%len(depths)]; width=1+i%4
    atoms=iter(r.sample(NAMES,128)); leaves=[next(atoms) for _ in range(width)]
    facts=leaves.copy(); prev=leaves.copy(); rules=[]
    for j in range(h-1):
        nxt=[next(atoms) for _ in prev]
        rules.extend(([a],b) for a,b in zip(prev,nxt)); prev=nxt
    q=next(atoms); rules.append((prev,q))
    # Alternative same-length proof of one branch through an extra intermediary.
    alternatives=int(h>=3 and i//(4*len(depths))%2==1)
    if alternatives:
        p=next(atoms); rules += [([leaves[0]],p),([p],rules[width][1])]
    spare=next(atoms)
    # Original SimpleLogic rule-priority sampler supplies a disjoint irrelevant component.
    unrelated=[next(atoms) for _ in range(r.randint(5,12))]
    state=random.getstate(); random.setstate(r.getstate())
    try: noise,noise_facts,_=upstream_logic.sample_rule_priority(unrelated); r.setstate(random.getstate())
    finally: random.setstate(state)
    rules.extend(noise); facts.extend(noise_facts); r.shuffle(rules); r.shuffle(facts)
    pivot=r.choice(leaves); neg=[spare if f==pivot else f for f in facts]
    order=list(range(len(facts)+len(rules))); r.shuffle(order)
    def render(fs):
        lv=closure(rules,fs)
        assert lv==upstream_logic.forward_chain(rules,fs)
        sentences=[f'Alice is {f} .' for f in fs]+['If Alice is '+' and '.join(p)+f' then Alice is {c} .' for p,c in rules]
        edges=[(p,'implies',c) for ps,c in rules for p in ps]
        relevant={v for v in leaves+prev+[q]}
        for ps,c in reversed(rules):
            if c not in unrelated: relevant.update(ps+[c])
        support=[k for k,orig in enumerate(order) if (orig<len(fs) and fs[orig] in relevant) or (orig>=len(fs) and rules[orig-len(fs)][1] in relevant)]
        row=item([sentences[k] for k in order],f'Is Alice {q} ?',str(q in lv).lower(),edges,support,
                 topology='horn',depth=h,proof_depth=lv.get(q),branches=width,alternative_proofs=1+alternatives,
                 relation_types=1,ood=h>8,intermediate_atoms=width*(h-1),irrelevant_rules=len(noise))
        row['proof']={'rules':rules,'facts':fs,'query':q}
        return row
    yes,no=render(facts),render(neg)
    assert yes['meta']['proof_depth']==h and no['answer']=='false'
    return (yes,no) if r.randrange(2) else (no,yes)
