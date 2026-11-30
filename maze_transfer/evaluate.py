"""Strict fixed-weight transfer evaluation. Outputs live outside the training tree."""
import argparse
import hashlib
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transport_reasoning.config import digest
from transport_reasoning.data import TaskData
from transport_reasoning.evaluation import evaluate_model, maze_valid, sync
from transport_reasoning.models import Encoder
from transport_reasoning.training import setup

from .dataset import MazeSet
from .models import build, length_weights, set_horizon, stock_config, trainable_hash
from .restore import PROTOCOL, ROOT, read, save, sha

ARCHIVED=('F4-graph','F4-uniform','R64-one')


def checkpoint(method,seed):
    directory=ROOT/('origin' if method in ARCHIVED else 'training')/method/f'seed_{seed}'
    path=directory/'checkpoint_best.pt'
    prov=read(directory/'provenance.json')
    raw=read(directory/'config.json')
    result=read(directory/'result.json')
    if sha(path)!=prov['checkpoint_sha256'] or digest(raw)[:16]!=prov['config_hash']:
        raise ValueError('Checkpoint or config hash mismatch')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if not (state['config']==raw and state['source_sha256']==prov['source_sha256'] and
            state['data_hash']==prov['data_hash'] and raw['seed']==seed==prov['seed'] and
            prov['model']==method and result['status']=='completed' and result['step']==raw['steps']==30000 and
            state['step']==prov['checkpoint_step']):
        raise ValueError('Checkpoint origin mismatch')
    if method in ARCHIVED:
        assert prov['data_hash']==read(PROTOCOL)['original_data_hash']
        assert result['source_sha256']==state['source_sha256'] and result['config']==raw
        assert raw.get('routing','learned')==('uniform' if method=='F4-uniform' else 'learned')
        assert raw['method']==('recurrent' if method=='R64-one' else 'binomial') and raw['hops']==16
    else:
        assert raw["architecture"]==method and raw["hops"]==16 and prov["data_hash"]==result["data_hash"]
    c=stock_config(raw)
    return directory,state,prov,c


@torch.no_grad()
def reference_check(state,c,device,native_logits,native_masks,native_solved,dataset,origin,prov):
    reference=Encoder(c).to(device).eval()
    reference.load_state_dict(state['model'],strict=True)
    target=TaskData(c,'test')
    assert target.manifest['data_hash']==state['data_hash'] and np.array_equal(target.ids,dataset.ids)
    official_logits=[]
    hook=reference.register_forward_hook(lambda _m,_inputs,out: official_logits.append(out.squeeze(-1).detach().cpu().numpy()))
    try:
        standard=evaluate_model(reference,target,c,device)
    finally:
        hook.remove()
    logits=np.concatenate(official_logits)
    delta=float(np.abs(logits-native_logits).max())
    assert np.array_equal(logits,native_logits) and np.array_equal(logits>=0,native_masks),delta
    assert standard['solved_rate']==float(native_solved.mean())==prov['historical_solved']
    with np.load(origin/'predictions.npz') as f:
        assert np.array_equal(f['ids'],dataset.ids) and np.array_equal(f['predictions'],native_masks)
    assert standard['vertex_f1']==prov['historical_vertex_f1']
    return dict(max_abs_logit_difference=delta,stock_masks_identical=True,archived_masks_identical=True,
                objects=len(target),stock_solved=standard['solved_rate'],stock_vertex_f1=standard['vertex_f1'])


@torch.inference_mode()
def evaluate(method,seed,dataset,r,batch_size=64,output_root=None):
    result_root=ROOT if output_root is None else Path(output_root)
    dest=result_root/'evaluations'/method/f'seed_{seed}'/dataset.name/f'r{r}'
    target=dest/'summary.json'
    if target.exists():
        done=read(target)
        if (sha(dest/'objects.npz')==done['objects_sha256'] and dataset.meta['sha256']==done['test_sha256']
            and sha(ROOT/('origin' if method in ARCHIVED else 'training')/method/f'seed_{seed}'/'checkpoint_best.pt')==done['checkpoint_sha256']):
            return done
        raise ValueError('Completed evaluation failed integrity check')
    dest.mkdir(parents=True,exist_ok=True)
    origin,state,prov,c=checkpoint(method,seed)
    device=setup(c)
    model=build(method,c).to(device)
    model.load_state_dict(state['model'],strict=True)
    before=trainable_hash(model)
    model.eval()
    set_horizon(model,method,r)
    assert before==trainable_hash(model) and not torch.is_grad_enabled() and all(not m.training for m in model.modules())
    seq=method.endswith('-seq')
    torch.cuda.reset_peak_memory_stats(device)
    all_logits=[]
    all_solved=[]
    elapsed_model=0.
    sync(device)
    started=time.perf_counter()
    for begin in range(0,len(dataset),batch_size):
        indices=np.arange(begin,min(begin+batch_size,len(dataset)))
        batch=dataset.batch(indices,device,seq)
        sync(device)
        tick=time.perf_counter()
        logits=model(batch).squeeze(-1)
        sync(device)
        elapsed_model+=time.perf_counter()-tick
        logits=logits.cpu().numpy()
        assert logits.shape==(len(indices),dataset.n) and np.isfinite(logits).all()
        pred=logits>=0
        a=dataset.graph(indices)
        valid=[maze_valid(graph,p,s,g) for graph,p,s,g in zip(a,pred,dataset.data['start'][indices],dataset.data['goal'][indices])]
        assert np.array_equal(valid,(pred==dataset.y[indices]).all(1))
        all_logits.append(logits)
        all_solved.extend(valid)
    duration=time.perf_counter()-started
    peak=torch.cuda.max_memory_allocated(device)
    logits=np.concatenate(all_logits)
    solved=np.asarray(all_solved)
    pred=logits>=0
    y=dataset.y.astype(bool)
    tp=(pred&y).sum(1)
    fp=(pred&~y).sum(1)
    fn=(~pred&y).sum(1)
    assert before==trainable_hash(model) and all(p.grad is None for p in model.parameters())
    parity=None
    if method=='F4-graph' and dataset.name=='dfs8' and r==16:
        parity=reference_check(state,c,device,logits,pred,solved,dataset,origin,prov)
    elif method in ARCHIVED and dataset.name=='dfs8' and r in ([64] if method=='R64-one' else [16]):
        with np.load(origin/'predictions.npz') as archive:
            assert np.array_equal(archive['ids'],dataset.ids) and np.array_equal(archive['predictions'],pred)
        parity=dict(archived_masks_identical=True)
    with tempfile.NamedTemporaryFile(dir=dest,suffix='.npz',delete=False) as f:
        np.savez_compressed(f,ids=dataset.ids,start=dataset.data['start'],goal=dataset.data['goal'],
                length=dataset.data['length'],solved=solved,tp=tp,fp=fp,fn=fn,pred_mask=np.packbits(pred,axis=1))
    Path(f.name).replace(dest/'objects.npz')
    # R64 recomputes attention and residual/FFN 64 times. Each block applies one hop.
    w=[0.,1.] if method=='R64-one' else length_weights(method,r)
    result=dict(method=method,seed=seed,source=prov['source'],train_size='8+12' if method=='F4-mix' else '8',
        train_count=100000 if method in ('F4-mix','F4-pool8') else 10000,train_horizon=64 if method=='R64-one' else 16,
        train_generator='dfs',format='sequence' if seq else 'graph',test=dataset.name,size=dataset.size,
        generator=dataset.meta['generator'],eval_horizon=r,objects=len(dataset),test_sha256=dataset.meta['sha256'],
        ids_sha256=dataset.meta['ids_sha256'],mask_sha256=dataset.mask_sha if seq else None,
        checkpoint_sha256=prov['checkpoint_sha256'],checkpoint_step=state['step'],trainable_sha256=before,
        objects_sha256=sha(dest/'objects.npz'),parameters=model.parameter_count(),eval_batch=batch_size,
        solved_n=int(solved.sum()),solved_pct=float(100*solved.mean()),tp=int(tp.sum()),fp=int(fp.sum()),fn=int(fn.sum()),
        vertex_f1=float(2*tp.sum()/(2*tp.sum()+fp.sum()+fn.sum())),inference_seconds=elapsed_model,
        evaluation_seconds=duration,peak_memory_bytes=peak,mean_filter_length=sum(i*p for i,p in enumerate(w)),
        length_weights=w,filter_length_scope='one block application',reference_check=parity)
    save(target,result)
    print(f'{method} seed {seed} {dataset.name} r{r}: {result["solved_n"]}/{len(dataset)}',flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,37,53,71])
    p.add_argument('--sets',nargs='+',default=['dfs8','dfs12','dfs16'])
    p.add_argument('--horizons',nargs='+',type=int,default=[16,32])
    p.add_argument('--batch',type=int,default=64)
    a=p.parse_args()
    datasets=[MazeSet(name) for name in a.sets]
    for seed in a.seeds:
        for data in datasets:
            for r in a.horizons:
                evaluate(a.method,seed,data,r,a.batch)


if __name__=='__main__':
    main()
