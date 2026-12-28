"""Reconstruct counts from packed cell masks and check the full registered design."""
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
import numpy as np
from .data import DATA
from .restore import PROTOCOL,ROOT,read,save,sha
from .tables import OUT,write_csv
from .models import positional_mask


def run(require_complete=False):
    OUT.mkdir(parents=True,exist_ok=True)
    registry=[]
    datasets={}
    ids_by_size=defaultdict(set)
    for path in sorted(DATA.glob('*.json')):
        row=read(path)
        name=row['name']
        archive=path.with_suffix('.npz')
        assert row['sha256']==sha(archive)
        with np.load(archive) as f:
            ids=f['ids'].tolist()
            n=row['size']**2
            datasets[name]=(ids,f['length'],np.unpackbits(f['y'],axis=1,count=n).astype(bool),f['start'],f['goal'])
        assert len(ids)==len(set(ids))==row['count'] and not (set(ids)&ids_by_size[row['size']])
        ids_by_size[row['size']].update(ids)
        registry.append({k:v for k,v in row.items() if k not in ('verified','length_counts')}|{'file':str(archive)})
    write_csv('dataset_registry.csv',registry)
    distributions=[]
    for name,(_,lengths,_,_,_) in datasets.items():
        for length,count in sorted(Counter(map(int,lengths)).items()):
            distributions.append({'dataset':name,'length_edges':length,'unique_mazes':count})
    write_csv('path_length_distribution.csv',distributions)
    records=[]
    for path in sorted((ROOT/'evaluations').glob('*/*/*/*/summary.json')):
        r=read(path)
        ids,lengths,y,start,goal=datasets[r['test']]
        nrow=len(ids)
        objects=path.with_name('objects.npz')
        assert sha(objects)==r['objects_sha256']
        with np.load(objects) as f:
            assert np.array_equal(f['ids'],ids) and np.array_equal(f['length'],lengths)
            assert np.array_equal(f['start'],start) and np.array_equal(f['goal'],goal)
            pred=np.unpackbits(f['pred_mask'],axis=1,count=r['size']**2).astype(bool)
            solved=(pred==y).all(1)
            counts=[(pred&y).sum(1),(pred&~y).sum(1),(~pred&y).sum(1)]
            assert np.array_equal(solved,f['solved']) and int(solved.sum())==r['solved_n']
            for k,arr in zip(('tp','fp','fn'),counts):
                assert np.array_equal(arr,f[k]) and int(arr.sum())==r[k]
        if r['method'].endswith('-seq'):
            import hashlib
            assert hashlib.sha256(positional_mask(r['size']**2).tobytes()).hexdigest()==r['mask_sha256']
        records.append((r['method'],r['seed'],r['test'],r['eval_horizon']))
    expected=set()
    for seed in read(PROTOCOL)['seeds']:
        for m in ('F4-graph','MAGNA-graph','Diffuser-seq','F4-seq','F4-mix','F4-pool8'):
            ds=['dfs8','dfs12','dfs16']
            if m not in ('F4-mix','F4-pool8'):
                ds+=['wilson8','wilson12','wilson16','long8']
            for name in ds:
                for r in (16,32):
                    expected.add((m,seed,name,r))
        for name in ('dfs8','long8'):
            for r in (16,32):
                expected.add(('F4-uniform',seed,name,r))
            expected.add(('R64-one',seed,name,64))
    missing=expected-set(records)
    assert len(set(records))==len(records) and not set(records)-expected
    save(OUT/'verification.json',dict(verified_evaluations=len(records),expected_evaluations=len(expected),
             individually_verified_predictions=1000*len(records),unique_ids_per_size={k:len(v) for k,v in ids_by_size.items()},
             registered_splits=len(registry),missing_count=len(missing),complete=not missing,
             missing=[list(k) for k in sorted(missing)]))
    if require_complete and missing:
        raise ValueError(f'{len(missing)} planned evaluations remain')
    print(f'{len(records)}/{len(expected)} evaluations verified, {len(registry)} datasets')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-complete',action='store_true')
    run(p.parse_args().require_complete)
