"""Fresh DFS mazes. No model predictions or path answers in masks."""
from pathlib import Path
import numpy as np
from graph import tree_maze, topology_id, path_label
import json
from hashlib import sha256

def independent(a,s,t):
    todo=[(s,-1,[s])]
    while todo:
        v,p,path=todo.pop()
        if v==t:return sorted(path)
        for w in np.flatnonzero(a[v]):
            if w!=v and w!=p:todo.append((w,v,path+[w]))
    raise ValueError('no path')

def encode(a,order,s,t):
    # ID i names the same grid cell in both representations. Coordinates implicit in ID.
    n=len(a)
    links=(a & ~np.eye(n,dtype=bool))[order]
    rows=np.zeros((n,8),np.int32)
    rows[:,0]=1 # Cell
    rows[:,1]=order+128
    rows[:,2]=2 # neighbors
    ii,jj=np.nonzero(links)
    offsets=np.arange(len(ii))-np.repeat(np.cumsum(links.sum(1))-links.sum(1),links.sum(1))
    rows[ii,3+offsets]=jj+128
    rows[:,-1]=3 # ;
    decoded=np.eye(n,dtype=bool)
    k,l=np.nonzero(rows[:,3:7])
    decoded[rows[k,1]-128,rows[k,l+3]-128]=True
    assert np.array_equal(a,decoded)
    text=np.r_[4,s+128,5,t+128,rows.ravel(),6,np.arange(n)+128].astype(np.int32)
    # Compact door code, same total tokens. Only neutral prefix is extended.
    size=int(np.sqrt(n))
    bits=np.zeros(n,np.int32)
    for k,d in enumerate((-size,size,-1,1)):
        bits|=(links[np.arange(n),(order+d)%n] & ((order+d>=0)&(order+d<n))).astype(np.int32)<<k
    compact=text.copy()
    compact[4:4+6*n]=0
    compact[4+6*n:4+8*n]=np.stack((order+128,bits+16),1).ravel()
    return text,compact,links.T + np.eye(n,dtype=bool)[:,order]

def build(dest):
    dest=Path(dest)
    dest.mkdir(exist_ok=True)
    known=set()
    stats={}
    for name,size,count,seed in [('train',8,10000,3512160),('dev8',8,1000,3512161),('dev12',12,1000,3512162)]:
        rng=np.random.default_rng(seed)
        out=[]
        while len(out)<count:
            a=tree_maze(size,rng)
            fp=topology_id(a,size)
            if fp in known:continue
            known.add(fp)
            n=len(a)
            assert np.array_equal(a,a.T) and a.sum()==3*n-2
            s,t=map(int,rng.choice(n,2,replace=False))
            y=path_label(a,s,t)
            assert list(np.flatnonzero(y))==independent(a,s,t)
            order=rng.permutation(n) if len(out)%2 else np.arange(n)
            x,c,legal=encode(a,order,s,t)
            assert np.array_equal(legal,a[:,order])
            out.append((x,c,legal,a,y.astype('int8'),fp))
        arrays=dict(zip(('text','compact','record','read','y','topology'),map(np.stack,zip(*out))))
        assert arrays['text'].shape==(count,5+9*size**2)
        np.savez(dest/(name+'.npz'),**arrays)
        stats[name]=dict(seed=seed,count=count,positive=float(arrays['y'].mean()),digest=sha256(arrays['topology'].tobytes()).hexdigest())
        print(name,stats[name],flush=True)
    (dest/'maze_ready.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':build('data')
