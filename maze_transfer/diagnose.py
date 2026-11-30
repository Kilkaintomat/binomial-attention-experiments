"""Probe coordinate and sequence-layout sensitivity without training or GPU use."""
import argparse
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from transport_reasoning.config import digest
from transport_reasoning.data import TaskData
from .dataset import MazeSet
from .evaluate import checkpoint
from .models import build,positional_mask
from .restore import ROOT,read,save,sha
from .tables import OUT,write_csv

METHODS=('MAGNA-graph','Diffuser-seq','F4-graph','F4-seq')


def data_checks(ds):
    ix=np.arange(min(64,len(ds)))
    ours=ds.batch(ix,'cpu')
    stock=object.__new__(TaskData)
    stock.config=SimpleNamespace(size=ds.size,task='maze',support='graph')
    stock.data={'a':ds.graph(ix),'start':ds.data['start'][ix],'goal':ds.data['goal'][ix],'y':ds.y[ix]}
    ref=stock.batch(ix,'cpu')
    return {k:torch.equal(ours[k],ref[k]) for k in ('x','mask','y')}


def vertical_support(ds):
    g=np.arange(ds.n).reshape(ds.size,ds.size)
    rows={}
    for name,start,end,ch in [('horizontal',g[:,:-1].ravel(),g[:,1:].ravel(),3),('vertical',g[:-1,:].ravel(),g[1:,:].ravel(),1)]:
        counts=ds.passages[:,start,ch].sum(0)
        direct=ds.positions[start,end].astype(int)+ds.positions[end,start].astype(int)
        rows[name+'_open_directed']=int(2*counts.sum())
        rows[name+'_supported_directed']=int((direct*counts).sum())
        rows[name+'_fraction']=float((direct*counts).sum()/(2*counts.sum()))
    return rows


def counterfactual_mask(side):
    ix=np.arange(64)//8*side+np.arange(64)%8
    return torch.from_numpy(positional_mask(side*side)[np.ix_(ix,ix)])


@torch.inference_mode()
def padded_control(model,ds,seq):
    reference=copy.deepcopy(model).double().eval()
    b=ds.batch(np.arange(4),'cpu',seq)
    x,mask=b['x'].double(),b['mask']
    mapping=torch.arange(64)//8*16+torch.arange(64)%8
    extended=torch.zeros((4,256,8),dtype=x.dtype)
    extended[:,mapping]=x
    a=torch.eye(256,dtype=torch.bool).expand(4,-1,-1).clone()
    a[:,mapping[:,None],mapping]=mask
    native=reference({'x':x,'mask':mask}).squeeze(-1)
    got=reference({'x':extended,'mask':a}).squeeze(-1)[:,mapping]
    maximum=float((native-got).abs().max())
    assert maximum<1e-9 and torch.equal(native>=0,got>=0)
    return maximum


@torch.inference_mode()
def run(seeds):
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    validation=MazeSet('val8')
    prefix=np.arange(256)
    ids_sha=digest(validation.ids[prefix].tolist())
    valrows=[]
    cells=[]
    stock={}
    supports={}
    controls=[]
    for size in (8,12,16):
        ds=MazeSet(f'dfs{size}')
        stock[str(size)]=data_checks(ds)
        assert all(stock[str(size)].values())
        supports[str(size)]=vertical_support(ds)
        for method in METHODS:
            for seed in seeds:
                path=ROOT/'evaluations'/method/f'seed_{seed}'/ds.name/'r16/objects.npz'
                with np.load(path) as f:
                    pred=np.unpackbits(f['pred_mask'],axis=1,count=ds.n).astype(bool)
                    gold=ds.y.astype(bool)
                    assert np.array_equal(f['ids'],ds.ids)
                    ends=pred[np.arange(len(ds)),f['start']]&pred[np.arange(len(ds)),f['goal']]
                    row=dict(method=method,seed=seed,size=size,objects=len(ds),r=16,solved=int(f['solved'].sum()),
                         both_endpoints_pct=float(100*ends.mean()),fp_mean=float(f['fp'].mean()),fn_mean=float(f['fn'].mean()),
                         le4_count=int(sum(f['length']<=4)),le4_solved=int(f['solved'][f['length']<=4].sum()))
                    for name,selected in [('train_range',(ds.rr<8)&(ds.cc<8)),('outside_range',(ds.rr>=8)|(ds.cc>=8))]:
                        v=pred[:,selected]
                        y=gold[:,selected]
                        row[name+'_fp_rate']=float((v&~y).sum()/(~y).sum()) if selected.any() else None
                        row[name+'_recall']=float((v&y).sum()/y.sum()) if selected.any() else None
                    cells.append(row)
    for method in METHODS:
        for seed in seeds:
            _,state,_,c=checkpoint(method,seed)
            model=build(method,c).eval()
            model.load_state_dict(state['model'],strict=True)
            seq=method.endswith('-seq')
            err=padded_control(model,validation,seq)
            controls.append(dict(method=method,seed=seed,disconnected_64_to_256_max_absolute_logit_error_float64=err))
            for variant in ['native','coordinates+4','coordinates+8']+(['position_stride12','position_stride16'] if seq else []):
                predictions=[]
                for start in range(0,256,32):
                    batch=validation.batch(prefix[start:start+32],'cpu',seq)
                    if variant.startswith('coordinates'):
                        batch['x'][:,:,4:6]+=int(variant.split('+')[1])
                    elif variant.startswith('position_stride'):
                        induced=counterfactual_mask(int(variant.removeprefix('position_stride')))
                        batch['mask']=induced.expand(len(batch['x']),-1,-1)
                    predictions.append((model(batch).squeeze(-1)>=0).numpy())
                pred=np.concatenate(predictions)
                y=validation.y[prefix].astype(bool)
                good=(pred==y).all(1)
                tp,fp,fn=int((pred&y).sum()),int((pred&~y).sum()),int((~pred&y).sum())
                valrows.append(dict(model=method,seed=seed,horizon=16,variant=variant,validation_n=256,
                            solved_n=int(good.sum()),solved_pct=float(100*good.mean()),vertex_f1=2*tp/(2*tp+fp+fn),
                            validation_ids_sha256=ids_sha,checkpoint_sha256=sha(ROOT/('origin' if method=='F4-graph' else 'training')/method/f'seed_{seed}'/'checkpoint_best.pt')))
    write_csv('diagnostic_validation.csv',valrows)
    write_csv('diagnostic_test_errors.csv',cells)
    save(OUT/'diagnostic_implementation.json',dict(stock_batch_bitwise=stock,positional_support=supports,padded_controls=controls,
         dtype_probes='float32 CPU',protocol_sha256=sha('configs/maze_transfer/diagnostic.json')))
    for row in valrows:
        print(row['model'],row['variant'],row['solved_n'],round(row['vertex_f1'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[11])
    run(p.parse_args().seeds)
