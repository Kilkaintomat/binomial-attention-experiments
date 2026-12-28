"""Post-training diagnostics on dev8, no held-out labels."""
from pathlib import Path
import numpy as np
import json
import torch
from model import Small
from train import atomic
from graph import path_label
from maze import encode

def make():
    rng=np.random.default_rng(81471)
    with np.load('data/dev8.npz') as data:
        x=data['text'][:128]; y=data['y'][:128]
        graphs=data['read'][:128]
    alt=x.copy();new_y=y.copy()
    reorder=x.copy()
    erased=x.copy();erased[:,[1,3]]=0
    for i,(inp,a) in enumerate(zip(x,graphs)):
        s,t=map(int,inp[[1,3]]-128)
        other=next(j for j in rng.permutation(64) if j not in (s,t))
        alt[i,3]=other+128
        new_y[i]=path_label(a,s,other)
        assert not np.array_equal(new_y[i],y[i])
        order=rng.permutation(64) if i%2==0 else np.arange(64)
        reorder[i]=encode(a,order,s,t)[0]
    long=np.pad(x,((0,0),(720,0)))
    assert long.shape[1]==1301
    return {'native':(x,y),'long':(long,y),'order':(reorder,y),'no_query':(erased,y),'retarget':(alt,new_y)}

@torch.no_grad()
def main():
    variants=make()
    for spec in json.loads(Path('A.json').read_text()):
        if not spec['name'].startswith('A-F'):continue
        d=Path('runs')/spec['name']
        m=Small(2,spec['r']).eval()
        m.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True))
        m.cuda()
        report={}; pred={}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for name,(x,y) in variants.items():
                p=np.concatenate([m(t,64).argmax(-1).cpu().numpy() for t in torch.from_numpy(x).cuda().split(8)])
                pred[name]=p
                report[name]=dict(n=len(y),exact=float(np.mean((p==y).all(1))),cell_f1=float(2*(p*y).sum()/max(1,p.sum()+y.sum())),
                    changed_fraction=float((p!=pred['native']).any(1).mean()))
        report['both_goals']=float(((pred['native']==variants['native'][1]).all(1)&(pred['retarget']==variants['retarget'][1]).all(1)).mean())
        atomic(d/'diagnostic.json',report)
        np.savez(d/'diagnostic.npz',**pred)
if __name__=='__main__':main()
