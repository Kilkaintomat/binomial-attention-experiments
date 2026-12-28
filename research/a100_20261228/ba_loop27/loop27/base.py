from pathlib import Path
import math, json, os, sys, time, csv, functools, copy
import numpy as np
import torch
from torch import nn
from maze_transfer.restore import sha, read, ROOT, ORIGINAL
from transport_reasoning.config import Config, write_json as put
from transport_reasoning.filters import coefficients
from transport_reasoning.models import Encoder
from transport_reasoning.evaluation import loss_for
from maze_transfer.models import build, stock_config, set_horizon, trainable_hash
from maze_transfer.dataset import MazeSet
from maze_transfer.evaluate import checkpoint
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
OUT=Path(os.environ.get('LOOP_OUTPUT','results/loop27'))
A=Path('assets')
V=ROOT/'validation_fixes_20261130'
S=(11,23,37,53,71)
EX=(83,97,109,127,139)
R,F,M,X,Y='R64-one','F4-graph','MAGNA-graph','Loop16x4','Loop4x16'
NATIVE={R:(64,1),F:(4,16),M:(4,16),X:(16,4),Y:(4,16)}
POS=read(ORIGINAL/'manifest.json')['pos_weight']
DEV=os.getenv('LOOP_DEVICE','cpu')
def table(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        d=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        d.writeheader();d.writerows(rows)
    t.replace(p)
def txt(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix('.tmp');t.write_text(body);t.replace(path)
def sync():
    if DEV=='cuda': torch.cuda.synchronize()
def archive_path(m,s):
    return ROOT/('training' if m==M else 'origin')/m/f'seed_{s}'
def config(m,s,lr=None):
    raw=read(archive_path(m if m in (F,R,M) else R,11)/'config.json')
    c=stock_config(raw);c.seed=s;c.device=DEV;c.threads=2
    if m in (X,Y):
        c.method='binomial';c.layers=1;c.recurrent_steps,c.hops=NATIVE[m]
    if lr is not None:c.lr=lr
    if s==101:c.stage='pilot'
    return c.validate()
class Shared(Encoder):
    # Encoder's recurrent path repeats Block 0. Keep its binomial coefficients.
    def __init__(self,c):
        assert c.method=='binomial' and c.layers==1
        super().__init__(c)
        self.c=copy.copy(c);self.c.method='recurrent'
def fresh(m,c):
    return Shared(c) if m in (X,Y) else build(m,c)
def load(m,s,path=None):
    if path is None:
        p,state,prov,c=checkpoint(m,s)
        h=prov['checkpoint_sha256']
    else:
        state=torch.load(path,map_location='cpu',weights_only=False)
        c=Config(**state['config']).validate();h=sha(path)
    c.device=DEV
    model=fresh(m,c)
    model.load_state_dict(state['model'],strict=True)
    return model.to(DEV).eval(),h
def adjust(model,m,t,r,alpha=.15):
    if m==R:
        assert r==1
        set_horizon(model,m,t)
    elif m==M:
        assert t==4
        set_horizon(model,m,r)
        for b in model.blocks:b.alpha=alpha
    else:
        if m in (X,Y): model.c.recurrent_steps=t
        else: assert t==4
        for b in model.blocks:b.fixed_coeff=coefficients('binomial',r).to(b.fixed_coeff)
    return model
def grid(m,size):
    for reach in (32,64,128,256):
        t,r=NATIVE[m]
        if m==M and reach not in (64,128):continue
        pairs=[(reach,1)] if m==R else [(t,reach//t)]
        if m in (X,Y) and reach!=64:pairs.append((reach//r,r))
        for t,r in pairs:
            for scale in ([False,True] if size!=8 else [False]):
                for a in ([False,True] if m==M and size!=8 else [False]):
                    yield t,r,scale,a
def equal_test(device):
    c=config(R,11);u=fresh(R,c)
    b=config(Y,11);b.hops=1;b.recurrent_steps=64
    v=Shared(b)
    assert trainable_hash(u)==trainable_hash(v)
    assert v.parameter_count()==u.parameter_count()==199297
    batch=MazeSet('dfs8').batch(np.arange(4),device)
    with torch.no_grad():
        a=u.to(device)(batch);z=v.to(device)(batch)
    assert torch.equal(a,z)
    return dict(max_diff=float((a-z).abs().max()),parameters=v.parameter_count())
@torch.no_grad()
def check(device):
    p=OUT/f'parity_{device}.json'
    ds=MazeSet('dfs8')
    record=dict(equal=equal_test(device),seeds={})
    for seed in S:
        model,h=load(R,seed);before=trainable_hash(model)
        assert model.c.recurrent_steps==64
        adjust(model,R,64,1)
        assert before==trainable_hash(model)
        masks=np.concatenate([(model(ds.batch(np.arange(i,min(i+64,len(ds))),device)).squeeze(-1)>=0).cpu().numpy() for i in range(0,len(ds),64)])
        with np.load(archive_path(R,seed)/'predictions.npz') as z:
            assert np.array_equal(ds.ids,z['ids'])
            diff=int(np.count_nonzero(masks!=z['predictions']))
        record['seeds'][seed]=dict(different_bits=diff,solved=float((masks==ds.y).all(1).mean()),sha=h)
        print(seed,record['seeds'][seed],flush=True);put(p,record)
    assert not any(e['different_bits'] for e in record['seeds'].values()),'DFS8 parity failed'
if __name__=='__main__':check(DEV)
