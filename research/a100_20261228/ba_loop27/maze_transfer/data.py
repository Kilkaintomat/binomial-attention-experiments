"""Compact, independently audited maze registry. Each topology is identified up to D4."""
import argparse
import concurrent.futures
import functools
import os
import tempfile
from pathlib import Path

import numpy as np
from transport_reasoning.config import digest
from transport_reasoning.data import path_label, topology_id, tree_maze

from .restore import ORIGINAL, PROTOCOL, ROOT, read, save, sha

DATA = ROOT / 'data'
FIELDS = ('ids','edges','y','start','goal','length')
SHARD_SIZE = 250


@functools.lru_cache(None)
def grid_edges(size):
    nodes = np.arange(size*size).reshape(size,size)
    return (np.concatenate((nodes[:,:-1].ravel(),nodes[:-1,:].ravel())),
            np.concatenate((nodes[:,1:].ravel(),nodes[1:,:].ravel())))


def adjacency(bits,size):
    left,right=grid_edges(size)
    edge=np.unpackbits(bits,axis=-1,count=len(left)).astype(bool)
    n=size*size
    a=np.broadcast_to(np.eye(n,dtype=bool), (len(edge),n,n)).copy()
    a[:,left,right]=a[:,right,left]=edge
    return a


def validate_tree(a, y, start, goal, size):
    n=size*size
    left,right=grid_edges(size)
    active=a[left,right]
    if int(active.sum())!=n-1 or int(a.sum())!=3*n-2 or not a.diagonal().all() or not np.array_equal(a,a.T):
        raise ValueError("Invalid undirected grid tree")
    graph=[[] for _ in range(n)]
    for v,w in zip(left[active].tolist(),right[active].tolist()):
        graph[v].append(w)
        graph[w].append(v)
    parent={start:-1}
    stack=[start]
    while stack:
        v=stack.pop()
        for w in graph[v]:
            if w not in parent:
                parent[w]=v
                stack.append(w)
    if len(parent)!=n or start==goal:
        raise ValueError("Invalid connectedness or endpoints")
    path=np.zeros(n,dtype=bool)
    v=goal
    while v!=-1:
        path[v]=True
        v=parent[v]
    if not np.array_equal(path,y):
        raise ValueError("DFS reconstruction disagrees with BFS label")
    return np.packbits(active), np.packbits(path), int(path.sum())-1


def new_rows(args):
    size, generator, master, shard, count, long_only=args
    rng=np.random.default_rng(np.random.SeedSequence([master,shard]))
    result=[]
    while len(result)<count:
        a=tree_maze(size,rng,generator)
        start,goal=map(int,rng.choice(size*size,2,replace=False))
        label=path_label(a,start,goal)
        if long_only and int(label.sum())-1<=32:
            continue
        e,y,length=validate_tree(a,label,start,goal,size)
        result.append((topology_id(a,size),e,y,start,goal,length))
    return result


def original_rows(split):
    mf=read(ORIGINAL/'manifest.json')
    assert mf['data_hash']==digest({k:v for k,v in mf.items() if k!='data_hash'})==read(PROTOCOL)['original_data_hash']
    path=ORIGINAL/f'{split}.npz'
    assert sha(path)==mf['files'][path.name]
    with np.load(path) as archive:
        d=dict(archive)
    rows=[]
    for a,y,s,g,key in zip(d['a'],d['y'],d['start'],d['goal'],d['ids']):
        assert topology_id(a,8)==key
        e,label,length=validate_tree(a,y,int(s),int(g),8)
        rows.append((str(key),e,label,int(s),int(g),length))
    return rows


def persist(name,rows,size,generator,seed,split,data_dir=DATA):
    data=dict(zip(FIELDS,map(np.asarray,zip(*rows))))
    for key in ('start','goal','length'):
        data[key]=data[key].astype(np.int16)
    path=data_dir/f'{name}.npz'
    with tempfile.NamedTemporaryFile(dir=data_dir,suffix='.npz',delete=False) as f:
        np.savez_compressed(f,**data)
    Path(f.name).replace(path)
    length=data['length']
    save(data_dir/f'{name}.json',dict(name=name,size=size,split=split,generator=generator,seed=seed,
         count=len(rows),sha256=sha(path),ids_sha256=digest(data['ids'].tolist()),length_min=int(length.min()),
         length_max=int(length.max()),length_mean=float(length.mean()),length_counts=np.bincount(length).tolist(),
         source_data_hash=read(PROTOCOL)['original_data_hash'] if name in ('train8','val8','dfs8') else None,
         verified=['D4 topology ID','self loops and symmetric open edges','connected N-1 grid tree','independent path reconstruction']))


def ids_of(name):
    path=DATA/f'{name}.npz'
    assert sha(path)==read(DATA/f'{name}.json')['sha256']
    with np.load(path) as f:
        return set(f['ids'].tolist())


def generate(name,size,generator,count,excluded,workers):
    master=read(PROTOCOL)['sets'][name]
    excluded=set(excluded)
    accepted=[]
    offset=0
    while len(accepted)<count:
        todo=count-len(accepted)
        counts=[min(SHARD_SIZE,todo-i) for i in range(0,todo,SHARD_SIZE)]
        args=[(size,generator,master,offset+i,c,name=='long8') for i,c in enumerate(counts)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers,len(args))) as ex:
            for records in ex.map(new_rows,args):
                for row in records:
                    if row[0] not in excluded:
                        excluded.add(row[0])
                        accepted.append(row)
        offset+=len(args)
    persist(name,accepted,size,generator,master,'train' if name.startswith('pool') else 'test')


def run(phase,workers):
    DATA.mkdir(parents=True,exist_ok=True)
    if phase=='first':
        for name,split in [('dfs8','test'),('val8','validation'),('train8','train')]:
            if not (DATA/f'{name}.json').exists():
                persist(name,original_rows(split),8,'dfs',20261009,split)
        parts=[ids_of(x) for x in ('dfs8','val8','train8')]
        assert len(set.union(*parts))==12000
        with np.load(DATA/'dfs8.npz') as f:
            lengths=f['length']
            assert ((lengths>4).sum(),(lengths>32).sum(),lengths.max())==(868,91,50)
        specs=[('dfs12',12,'dfs',1000,[]),('dfs16',16,'dfs',1000,[])]
    elif phase=='holdouts':
        specs=[('wilson8',8,'wilson',1000,['train8','val8','dfs8']),
               ('wilson12',12,'wilson',1000,['dfs12']),('wilson16',16,'wilson',1000,['dfs16']),
               ('long8',8,'dfs',1000,['train8','val8','dfs8','wilson8'])]
    else:
        specs=[('pool8',8,'dfs',100000,['train8','val8','dfs8','wilson8','long8']),
               ('pool12',12,'dfs',50000,['dfs12','wilson12'])]
    for name,size,generator,count,forbid in specs:
        excluded=set().union(*(ids_of(x) for x in forbid))
        if not (DATA/f'{name}.json').exists():
            generate(name,size,generator,count,excluded,workers)
        ids=ids_of(name)
        assert len(ids)==count and not (ids & excluded)
        print(name,count,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['first','holdouts','pools'])
    p.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    args=p.parse_args()
    run(args.phase,args.workers)
