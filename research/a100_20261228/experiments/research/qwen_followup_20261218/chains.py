"""Deterministic word-level tasks for Qwen3.5 from scratch. No test split is read."""
import os, json, random, re, collections, hashlib
from pathlib import Path
import numpy as np
from functools import lru_cache

DEPTHS=(1,2,3,4,5,6,7,8,16,32)
SIZES=dict(vt=4,pronto=2,phop=5,stepgame=9,clutrr=17)
WORDS={0:'_',1:';',2:'=',3:'copies',4:'value?',5:'all',6:'are',7:'no',8:'is',9:'Eve',10:'?',11:'relative_to',12:'direction?',13:'sequence',14:'hop',15:'answer',16:'red',17:'blue',18:'green',19:'gold'}
WORDS.update({32+i:'direction(%d,%d)'%(i//3-1,i%3-1) for i in range(9)})
WORDS.update({48+i:chr(65+i) for i in range(4)})
WORDS.update({128+i:'E%d'%i for i in range(256)})
LENGTH=544
def fixed(xs):
    assert len(xs)<=LENGTH
    return [0]*(LENGTH-len(xs))+xs

def phop(seq,d):
    last={};jump=[]
    for i,c in enumerate(seq):
        jump.append(last[c]+1 if c in last else -1)
        last[c]=i
    cur=len(seq)-1
    for _ in range(d):
        if cur>=0:cur=jump[cur]
    return 4 if cur<0 else seq[cur]-48

def slow_phop(seq,d):
    for _ in range(d):
        if not seq:return 4
        try:i=len(seq)-2-seq[:-1][::-1].index(seq[-1])
        except ValueError:return 4
        seq=seq[:i+2]
    return seq[-1]-48 if seq else 4

def phop_row(rng,d,variant):
    if variant=='iid':
        seq=rng.choices(range(48,52),k=256)
    else:
        seq=[rng.randrange(48,52)]
        for _ in range(255):seq.append(48+(seq[-1]-48+rng.randrange(1,4))%4)
    y=phop(seq,d)
    assert y==slow_phop(seq,d)
    return fixed([13]+seq+[14]*d+[15]),y

def signed(x):return int(x>0)-int(x<0)
def direction(x,y):return (signed(x)+1)*3+signed(y)+1
def walk_check(rows,a,b):
    graph={}
    for u,r,v,_ in rows:
        assert u not in graph
        graph[u]=(v,(r-32)//3-1,(r-32)%3-1)
    x=y=n=0
    while a!=b:
        a,dx,dy=graph[a]
        x+=dx;y+=dy;n+=1
    return direction(x,y),n

def examples(task,d,seed,shuffled,number):
    """Same graph queries for both orders. Stable, distinct order RNG."""
    rng=random.Random(seed)
    perm=random.Random(seed^0xAAA33)
    if task=='phop':
        return [phop_row(rng,d,shuffled) for _ in range(number)]
    result=[]
    while len(result)<number:
        ids=rng.sample(range(128,384),132)
        c=[ids[33*i:33*i+33] for i in range(4)]
        rows=[];queries=[]
        if task=='vt':
            colors=rng.sample(range(16,20),4)
            rows=[[c[k][0],2,colors[k],1] for k in range(4)]
            for j in range(1,33):
                for k in rng.sample(range(4),4):rows.append([c[k][j],3,c[k][j-1],1])
            env={a:b for a,_,b,_ in rows}
            for k in range(4):
                z=c[k][d]
                for _ in range(d+1):z=env[z]
                assert z==colors[k]
                queries.append(([4,c[k][d],15],z-16))
        elif task=='pronto':
            # Each pair of chains shares an endpoint but entails opposite explicit predicates.
            for j in range(32):
                for k in rng.sample(range(4),4):
                    target=c[k-(k%2)][32] if j==31 else c[k][j+1]
                    rows.append([7 if j==31 and k%2 else 5,c[k][j],6,target])
            rules={x:(mode,z) for mode,x,_,z in rows}
            for k in range(4):
                source=c[k][32-d]
                z=source;steps=0
                while z in rules:
                    mode,z=rules[z];steps+=1
                    if mode==7:break
                assert z==c[k-(k%2)][32] and steps==d and (mode==5)==(k%2==0)
                queries.append(([9,8,source,1,8,9,z,10,15],int(mode==5)))
        elif task=='stepgame':
            offsets=[(x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y]
            walks=[rng.choices(offsets,k=32) for _ in range(4)]
            for j in range(1,33):
                for k in rng.sample(range(4),4):
                    dx,dy=walks[k][j-1]
                    rows.append([c[k][j],32+direction(dx,dy),c[k][j-1],1])
            for k in range(4):
                dx,dy=map(sum,zip(*walks[k][:d]))
                label=direction(dx,dy)
                assert walk_check(rows,c[k][d],c[k][0])==(label,d)
                queries.append(([12,c[k][d],11,c[k][0],15],label))
        else:raise ValueError(task)
        if shuffled=='shuffle':perm.shuffle(rows)
        body=[tok for row in rows for tok in row]
        rng.shuffle(queries)
        for q,label in queries:result.append((fixed(body+q),label))
    rng.shuffle(result)
    return result[:number]

@lru_cache(maxsize=1)
def clutrr():
    directory=Path(os.environ.get('CLUTRR_DIR','../graph_complexity/datasets/clutrr'))
    data={s:[json.loads(r) for r in (directory/(s+'.jsonl')).read_text().splitlines()] for s in ('train','validation')}
    def groups(split):return {r['meta']['family_key'] for r in data[split]}
    assert not groups('train')&groups('validation')
    labels=sorted({r['answer'] for r in data['train']})
    assert len(labels)==17
    def split(prompt):return re.findall(r'\[[^]]+\]|\w+|[^\s\w]',prompt.lower())
    vocab=collections.Counter(w for r in data['train'] for w in split(r['prompt']) if not w.startswith('['))
    words={w:384+i for i,(w,_) in enumerate(vocab.most_common(640))}
    output={}
    for part,rows in data.items():
        by_depth=collections.defaultdict(list)
        for row in rows:
            names={};x=[]
            name_pool=random.Random(row['id']).sample(range(320,384),64)
            for w in split(row['prompt']):
                if w.startswith('['):
                    if w not in names:names[w]=name_pool[len(names)]
                    x.append(names[w])
                elif w in words:x.append(words[w])
                else:x.extend(64+b for b in w.encode('utf-8'))
            by_depth[row['meta']['depth']].append((fixed(x),labels.index(row['answer'])))
        output[part]=by_depth
    return output,labels,words

def tensorize(rows):
    import torch
    x,y=zip(*rows)
    return torch.as_tensor(np.asarray(x,dtype='int32'),device='cuda'),torch.tensor(y,device='cuda')[:,None]

class Language:
    def __init__(self,task,seed,steps,bs):
        self.task,self.seed,self.steps,self.bs=task,seed,steps,bs
        self.classes=SIZES[task]
        if task=='clutrr':self.family=clutrr()[0]
    def rows(self,i):
        # Shared schedule, even when compute matching changes number of updates.
        cap=(1,2,4,8)[min(3,i*4//self.steps)]
        seed=100000000*self.seed+i
        rng=random.Random(seed)
        if self.task=='clutrr':
            depths=list(range(2,max(2,min(cap,4))+1))
            return [rng.choice(self.family['train'][rng.choice(depths)]) for _ in range(self.bs)]
        depth=rng.randint(1,cap)
        variant=rng.choice(['iid','no_adjacent'] if self.task=='phop' else ['direct','shuffle'])
        return examples(self.task,depth,seed+9876543210,variant,self.bs)
    def batch(self,i):
        x,y=tensorize(self.rows(i))
        return x,y,None
    def validation(self):
        def pack(rows):
            x,y=tensorize(rows)
            return x,y,y,y  # shape-compatible placeholders for the unused Maze mask fields
        if self.task=='clutrr':
            for depth,rows in sorted(self.family['validation'].items()):
                yield 'dev'+str(depth),pack(rows)
            return
        variants=['iid','no_adjacent'] if self.task=='phop' else ['direct','shuffle']
        for d in DEPTHS:
            for v in variants:
                rows=examples(self.task,d,7730600+d,v,128)
                yield f'dev_{d}_{v}',pack(rows)

if __name__=='__main__':
    for task in SIZES:
        lang=Language(task,11,800,32)
        for i in range(0,800,31):
            rows=lang.rows(i)
            assert all(len(x)==LENGTH and max(x)<1024 and 0<=y<lang.classes for x,y in rows)
        if task=='clutrr':
            print(task,{k:sum(map(len,v.values())) for k,v in clutrr()[0].items()})
            continue
        for d in DEPTHS:
            variants=('iid','no_adjacent') if task=='phop' else ('direct','shuffle')
            a,b=[examples(task,d,7730600+d,v,128) for v in variants]
            if task!='phop':
                assert [y for _,y in a]==[y for _,y in b]
                assert all(sorted(x)==sorted(z) for (x,_),(z,_) in zip(a,b))
            if task=='vt':
                for block in (a,b):
                    hit=sum([t for t in x if 16<=t<20][-1]-16==y for x,y in block)
                    assert hit==32
            if task=='pronto':assert sum(y for _,y in a)==64
        print(task,'PASS',LENGTH,DEPTHS)
