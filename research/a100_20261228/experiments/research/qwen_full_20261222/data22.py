"""Independent train and validation RNG domains. No test generator."""
from common18 import *
import numpy as np
from functools import lru_cache
from chains import examples, phop_row
from graph import path_label
PILOT_DATA=Path('dfs')
DEPTHS=tuple(range(1,9))+(12,)
CLASSES={'clutrr':17,'fullvt':4,'vt':4,'two':8,'step':4,'pronto':2,'phop':5,'nodes':2,'doors':2,'masked':2,'free':2}
MAZE=('nodes','masked','free','doors')
def group_size(task,d):
    return {'fullvt':4,'vt':4,'step':4,'pronto':4,'two':2 if d>=2 else 1}.get(task,1)
def item(task,d,seed,sh,length):
    g=random.Random(seed); perm=random.Random(seed^9123912)
    if task=='fullvt':
        rows=examples('vt',d,seed,'shuffle' if sh else 'direct',4)
        return [(x,y,next(i+2 for i in range(13,541,4) if x[i]==x[-2])) for x,y in rows]
    if task=='phop':
        x,y=phop_row(g,d,'no_adjacent')
        return [([t for t in x if t],y,-1)]
    if task=='pronto':
        pairs=examples('pronto',d,seed,'shuffle' if sh else 'direct',4)
        # One-token "all/no" predicate. Strip the redundant "are" connector.
        return [([t for t in x if t not in (0,6)],y,-1) for x,y in pairs]
    rows=[];items=[]
    if task=='two':
        assert 1<=d<=16
        z=g.sample(range(128,384),(d+1)*8)
        colors=g.sample(range(16,24),8)
        cell=lambda j,i:z[8*j+i]
        rows=[[cell(0,i),2,colors[i],1] for i in range(8)]
        maps=[]
        for j in range(1,d+1):
            maps.append([g.sample(range(8),8),g.sample(range(8),8)])
            group=[[cell(j,i),50+r,cell(j-1,maps[-1][r][i]),1] for i in range(8) for r in range(2)]
            g.shuffle(group);rows+=group
        def follow(i,word):
            for level,r in enumerate(word):i=maps[-level-1][r][i]
            return colors[i]-16
        for _ in range(128):
            start=g.randrange(8);word=g.choices((0,1),k=d)
            words=[word]
            if d>1:
                alt=word.copy();g.shuffle(alt)
                if alt==word or follow(start,alt)==follow(start,word):continue
                words.append(alt)
            break
        else:return item(task,d,seed+1700000003,sh,length)
        for word in words:
            items.append(([4,cell(d,start)]+[50+r for r in word]+[15],follow(start,word),-1))
    else:
        z=g.sample(range(128,384),4*(d+1));c=lambda j,k:z[4*j+k]
        if task=='vt':
            cols=g.sample(range(16,20),4)
            rows=[[c(0,k),2,cols[k],1] for k in range(4)]
            for j in range(1,d+1):
                rows += [[c(j,k),3,c(j-1,k),1] for k in g.sample(range(4),4)]
            items=[([4,c(d,k),15],cols[k]-16,c(d,k)) for k in range(4)]
        elif task=='step':
            # Four rotations of one walk. Their net displacement cancels exactly.
            steps=[(1,0)] if d%2 else [(1,1),(1,-1)]
            for _ in range((d-len(steps))//2):
                dx,dy=g.choice([(u,v) for u in (-1,0,1) for v in (-1,0,1) if u or v])
                steps.extend([(dx,dy),(-dx,-dy)])
            angles=g.sample(range(4),4)
            dirs=[(1,0),(0,1),(-1,0),(0,-1)]
            groups=[[] for _ in range(d)]
            for k,ang in enumerate(angles):
                g.shuffle(steps)
                sx=sy=0
                for j,(dx,dy) in enumerate(steps):
                    for _ in range(ang):dx,dy=-dy,dx
                    groups[j].append([c(j+1,k),32+3*(dx+1)+dy+1,c(j,k),1])
                    sx+=dx;sy+=dy
                assert (np.sign(sx),np.sign(sy))==dirs[ang]
                items.append(([12,c(d,k),11,c(0,k),15],ang,-1))
            for group in groups:g.shuffle(group);rows+=group
        else:raise KeyError(task)
    if sh:perm.shuffle(rows)
    g.shuffle(items)
    body=[t for r in rows for t in r]
    ptr={r[0]:4*i+2 for i,r in enumerate(rows)}
    # absolute positions of source tokens before the neutral prefix is prepended
    a=[(body+q,y,ptr[mark] if mark!=-1 else -1) for q,y,mark in items]
    assert all(len(x)<=length for x,_,_ in a)
    return a
def make_text(task,d,seed,order,n,length):
    group=group_size(task,d)
    assert n%group==0
    x=np.zeros((n,length),np.int32)
    y=np.zeros((n,1),np.int64);source=np.full(n,-1,np.int64)
    for i in range(0,n,group):
        rows=item(task,d,seed+i,order=='shuffle',length)
        assert len(rows)==group
        for k,(seq,label,pos) in enumerate(rows):
            x[i+k,-len(seq):]=seq;y[i+k]=label
            if pos>=0:source[i+k]=length-len(seq)+pos
    return x,y,source,None
@lru_cache(maxsize=2)
def mazes(split):
    assert split in ('train','dev8')
    with np.load(PILOT_DATA/(split+'.npz')) as f:return f['text'],f['read'],f['y']
@lru_cache(maxsize=1)
def large_mazes():
    with np.load('../qwen35_text_20261216/data/dev12.npz') as f:return f['text'],f['read'],f['y']
@lru_cache(maxsize=2)
def pilot_mazes(split):
    assert split in ('train','dev8')
    with np.load('../qwen35_text_20261216/data/'+split+'.npz') as f:return f['text'],f['read'],f['y']
def maze_batch(task,indices,train,swap=False,side=8,november=False):
    assert side==8 or (side==12 and not train and task in ('free','masked','doors'))
    xx,aa,yy=large_mazes() if side==12 else (mazes if november else pilot_mazes)('train' if train else 'dev8')
    x=xx[indices].copy();a=aa[indices];y=yy[indices].astype('int64')
    cells=side**2
    n=len(x);s=x[:,1]-128;t=x[:,3]-128
    if swap:
        for i in range(n):
            new=(int(t[i])+1)%cells
            if new==s[i]:new=(new+1)%cells
            t[i]=new;y[i]=path_label(a[i],int(s[i]),int(new))
            assert not np.array_equal(y[i],yy[indices[i]])
    if task=='nodes':
        z=np.arange(64);features=np.zeros((n,64,8),np.float32)
        for k,delta in enumerate((-8,8,-1,1)):
            features[:,:,k]=a[:,z,(z+delta)%64]
        features[:,:,4]=z//8;features[:,:,5]=z%8
        features[np.arange(n),s,6]=1;features[np.arange(n),t,7]=1
        return features,y,None,a
    x[:,3]=128+t
    if task=='free':return x,y,None,None
    if task=='doors':
        order=x[:,5:4+8*cells:8].copy()-128
        code=np.zeros_like(order)
        for k,offset in enumerate((-side,side,-1,1)):
            code|=a[np.arange(n)[:,None],order,(order+offset)%cells].astype(code.dtype)<<k
        x[:,4:4+6*cells]=0
        x[:,4+6*cells:4+8*cells]=np.stack((order+128,code+16),2).reshape(n,-1)
        return x,y,None,None
    # Legal graph links between fact summaries and per-cell output positions.
    return x,y,x[:,5:4+8*cells:8].astype('int64')-128,a
def cldata(rows):
    x,y=zip(*rows)
    return np.asarray(x,dtype=np.int32),np.asarray(y,dtype=np.int64)[:,None],None,None
def train_batch(cfg,i,phase,seed):
    task=cfg['task'];bs=cfg['batch']
    rng=random.Random(seed*10**8+i)
    if task in MAZE:return maze_batch(task,rng.sample(range(10000),bs),True)
    if task=='clutrr':
        from chains import clutrr
        pool=clutrr()[0]['train']
        return cldata([rng.choice(pool[rng.randint(2,2+phase)]) for _ in range(bs)])
    if task=='vt' and cfg.get('debug'):
        dep=1
        return make_text('vt',1,10**12+seed*10**8+(0 if cfg['debug']=='memorize' else i)*64,'direct',bs,cfg['length'])
    lo,hi=((1,2),(3,4),(5,8))[phase]
    dep=rng.randint(1,lo-1) if phase>0 and rng.random()<.30 else rng.randint(lo,hi)
    if task in ('vt','step','two') and cfg.get('independent',True):
        direct=rng.choice([True,False])
        rows=[item(task,dep,10**13+seed*10**8+i*64+k,not direct,cfg['length'])[0] for k in range(bs)]
        n=cfg['length'];prefix=n-len(rows[0][0])
        x=np.zeros((bs,n),np.int32);x[:,prefix:]=[v[0] for v in rows]
        return x,np.asarray([v[1] for v in rows],np.int64)[:,None],np.asarray([prefix+v[2] if v[2]>=0 else -1 for v in rows],np.int64),None
    return make_text(task,dep,10**13+seed*10**8+i*64,rng.choice(('direct','shuffle')),bs,cfg['length'])
def validation(task,d,order,n,length,domain=0):
    # Separate IDs for scheduled probes, LR search, final validation and conditional diagnostics.
    if task=='clutrr':
        from chains import clutrr
        return cldata(clutrr()[0]['validation'][d])
    if task in MAZE:
        pool=range(1000) if d==12 else (range(512) if domain==2 else range(512,1000))
        return maze_batch(task,np.asarray(pool[:n]),False,swap=order=='retarget',side=d)
    return make_text(task,d,700000000000+domain*10000000+d*10000,order,n,length)
def audit_task(task):
    checks=[]
    for d in DEPTHS:
        for order in ('direct','shuffle'):
            x,y,src,_=validation(task,d,order,256,896,8)
            y=y.ravel()
            if task=='two':
                if d>1:
                    for idx in range(0,len(y),2):
                        end=-d-1
                        assert np.array_equal(x[idx,:end],x[idx+1,:end])
                        assert sorted(x[idx,end:-1])==sorted(x[idx+1,end:-1])
                        assert y[idx]!=y[idx+1]
                last=[];single=[]
                for seq,label in zip(x,y):
                    facts=seq[seq!=0][:-d-3].reshape(-1,4)
                    words=seq[-d-1:-1]
                    cols={a:b-16 for a,r,b,_ in facts if r==2}
                    pointers={(a,r):b for a,r,b,_ in facts if r!=2}
                    pos=seq[-d-2]
                    last.append(list(cols.values())[-1])
                    single.append((pointers[pos,words[-1]]-128)%8)
                    for w in words:pos=pointers[pos,w]
                    assert label==cols[pos]
                checks.append(dict(depth=d,order=order,last_color=float((y==last).mean()),single_pointer=float((y==single).mean())))
            if task=='step':
                assert all(len(set(z))==4 for z in y.reshape(-1,4))
                for seq in x[::4]:
                    a=seq[(seq>=32)&(seq<41)]-32
                    assert (a//3-1).sum()==0 and (a%3-1).sum()==0
                checks.append(dict(depth=d,order=order,sum_edges=float((y==0).mean()),same_answer=.25))
            if task=='vt':
                for j,z in enumerate(x):
                    assert z[src[j]-2]==z[-2]
                    a={i:b for i,r,b,_ in z[z>0][:-3].reshape(-1,4)}
                    v=z[-2]
                    for _ in range(d+1):v=a[v]
                    assert v==y[j]+16
    if task=='step':assert max(r['sum_edges'] for r in checks)<=.30 and max(r['same_answer'] for r in checks)<=.30
    return checks
if __name__=='__main__':
    for task in ('vt','step','two'):
        checks=audit_task(task)
        if checks:table(directory('audit')/(task+'.csv'),checks)
        print(task,'PASS',len(checks))
