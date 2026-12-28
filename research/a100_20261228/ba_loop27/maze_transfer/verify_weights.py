"""Audit checkpoint identity, validation selection, training split and resume states."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transport_reasoning.config import digest
from .data import DATA
from .evaluate import ARCHIVED,checkpoint
from .models import build
from .restore import ROOT,read,save,sha
from .tables import OUT,write_csv


def ranked(metrics,archived):
    data=[json.loads(line) for line in metrics.read_text().splitlines()]
    sk,lk=('solved_rate','loss') if archived else ('validation_solved','validation_loss')
    return max(data,key=lambda row:(row[sk],-row[lk],-row['step']))['step']


def verify(backup=None):
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    archive_bins=[]
    with np.load(DATA/'dfs8.npz') as original:
        truth=np.unpackbits(original['y'],axis=1,count=64).astype(bool)
        ids=original['ids']
        lengths=original['length']
    torch.set_num_threads(1)
    for file in sorted([*(ROOT/'origin').glob('*/seed_*/provenance.json'),*(ROOT/'training').glob('*/seed_*/provenance.json')]):
        p=read(file)
        method,seed=p['model'],p['seed']
        directory,state,prov,c=checkpoint(method,seed)
        model=build(method,c)
        model.load_state_dict(state['model'],strict=True)
        archived=method in ARCHIVED
        cfg=read(directory/'config.json')
        val_audit='archived published step and weight hash'
        if archived and backup:
            orig=backup/'backup/full-campaign'/p['archived_path']
            meta=backup/'manifests'/f"backup-group-maze-{'R64-' if method=='R64-one' else ''}seed{seed}-completed.json"
            hashes=read(meta)['files']
            metrics=orig.parent/'metrics.jsonl'
            assert sha(metrics)==hashes[str(metrics.relative_to(backup/'backup/full-campaign'))]['sha256']
            assert ranked(metrics,True)==state['step']
            val_audit='max solved, min loss, earliest exact tie, rechecked from archived metrics'
        elif not archived:
            metrics=directory/'metrics.jsonl'
            assert ranked(metrics,False)==state['step']==state['best_step']
            val_audit='max solved, min loss, earliest exact tie, rechecked from new metrics'
            manifest=read(directory/'data_manifest.json')
            for rec in manifest['ordered_pools']:
                path=DATA/(rec['set']+'.npz')
                assert rec['file_sha256']==sha(path)
                with np.load(path) as d:
                    assert rec['selected_ids_sha256']==digest(d['ids'][:rec['count']].tolist())
            if method in ('F4-mix','F4-pool8'):
                assert digest(manifest)==state['data_hash']
            else:
                assert manifest['original']==state['data_hash']
            assert sha(directory/'checkpoint_last.pt')==p['last_sha256']
            last=torch.load(directory/'checkpoint_last.pt',map_location='cpu',weights_only=False)
            assert last['step']==30000 and last['config']==cfg and last['best_step']==state['step']
            assert all(k in last for k in ('optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','data_rng'))
            assert last['scheduler']['last_epoch']==30000 and last['optimizer']['state']
            assert last['data_hash']==state['data_hash'] and last['source_sha256']==state['source_sha256']
            del last
        timing=read(directory/'result.json')
        if archived:
            predictions=directory/'predictions.npz'
            assert sha(predictions)==p['archived_predictions_sha256']
            with np.load(predictions) as f:
                pred=f['predictions'].astype(bool)
                good=(pred==truth).all(1)
                assert np.array_equal(ids,f['ids']) and np.array_equal(lengths,f['path_lengths'])
                assert np.array_equal(good,f['solved']) and good.mean()==p['historical_solved']
            counts=[(pred&truth).sum(1),(pred&~truth).sum(1),(~pred&truth).sum(1)]
            tp,fp,fn=(int(v.sum()) for v in counts)
            assert 2*tp/(2*tp+fp+fn)==p['historical_vertex_f1']
            for label,lo,hi in [('1–4',1,4),('5–8',5,8),('9–16',9,16),('17–32',17,32),('33+',33,999)]:
                select=(lengths>=lo)&(lengths<=hi)
                tp,fp,fn=(int(v[select].sum()) for v in counts)
                archive_bins.append(dict(method=method,seed=seed,length_bin=label,objects=int(select.sum()),
                       solved_n=int(good[select].sum()),solved_pct=float(100*good[select].mean()),tp=tp,fp=fp,fn=fn,
                       vertex_f1=2*tp/(2*tp+fp+fn),source='November archived prediction masks',train_size=8,
                       test_size=8,generator='dfs',format='graph',horizon=64 if method=='R64-one' else 16))
        rows.append(dict(model=method,seed=seed,source=p['source'],step=state['step'],completed_steps=30000,
            config_hash=p['config_hash'],training_source_sha256=p['source_sha256'],data_hash=p['data_hash'],
            checkpoint_sha256=p['checkpoint_sha256'],parameters=model.parameter_count(),routing=cfg.get('routing','learned'),
            train_horizon=64 if method=='R64-one' else cfg['hops'],rank_check=val_audit,
            training_seconds=timing['training_seconds'],validation_seconds=timing['evaluation_seconds'],elapsed_seconds=timing['elapsed_seconds'],
            train_peak_memory_bytes=timing['train_peak_memory_bytes'],resumed_state_final_sha256=p.get('last_sha256','')))
    write_csv('checkpoint_registry.csv',rows)
    write_csv('archived_native_length_check.csv',archive_bins)
    print('Verified weights',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    verify(p.parse_args().archive)
