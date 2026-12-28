import numpy as np
from graph import tree_maze,topology_id,path_label
from pathlib import Path
from common18 import digest,put
from maze import encode
rng=np.random.default_rng(20261009);known=set()
Path('dfs').mkdir(exist_ok=True)
for split,count in [('train',10000),('dev8',1000)]:
    graphs=[];orders=np.random.default_rng(221200+count)
    while len(graphs)<count:
        a=tree_maze(8,rng,'dfs');k=topology_id(a,8)
        if k in known:continue
        known.add(k);s,t=map(int,rng.choice(64,2,replace=False))
        y=path_label(a,s,t)
        order=orders.permutation(64) if len(graphs)%2 else np.arange(64)
        x,_,legal=encode(a,order,s,t)
        assert np.array_equal(legal,a[:,order])
        graphs.append((a,y,x))
    a,y,x=map(np.stack,zip(*graphs))
    w=(1-y.mean())/y.mean()
    if split=='train':assert abs(w-2.624768496230807)<1e-8,w
    print(split,a.shape,w,flush=True)
    np.savez('dfs/'+split+'.npz',read=a,y=y,text=x)
    put('dfs/'+split+'.json',dict(n=count,sha=digest(a,y,x),weight=w))
