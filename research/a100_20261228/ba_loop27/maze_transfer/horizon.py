"""Prespecified follow-up beyond r=32, with separate exploratory and fresh DFS tests."""
import argparse
import concurrent.futures
import csv
import math
from pathlib import Path
import statistics
import numpy as np

from .data import DATA,ids_of,new_rows,persist
from .dataset import MazeSet
from .evaluate import evaluate
from .restore import ROOT,read,save,sha
from .tables import OUT,T95,mean_sd,write_csv

PLAN=Path('configs/maze_transfer/horizon_extension.json')
EXTRA=ROOT/'horizon_extension'
EXCLUDE={8:['dfs8','val8','train8','pool8','wilson8','long8'],12:['dfs12','wilson12','pool12'],16:['dfs16','wilson16']}


def prepare(workers):
    plan=read(PLAN)
    for size in plan['sizes']:
        name=f'fresh{size}'
        forbidden=set.union(*(ids_of(k) for k in EXCLUDE[size]))
        if not (DATA/f'{name}.json').exists():
            rows=[]
            batch=0
            while len(rows)<1000:
                wanted=1000-len(rows)
                args=[(size,'dfs',plan['confirmatory'][name],batch+i,min(250,wanted-j),False)
                      for i,j in enumerate(range(0,wanted,250))]
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                    for part in pool.map(new_rows,args):
                        for row in part:
                            if row[0] not in forbidden:
                                rows.append(row)
                                forbidden.add(row[0])
                batch+=len(args)
            persist(name,rows,size,'dfs',plan['confirmatory'][name],'test')
        ids=ids_of(name)
        assert len(ids)==1000 and not any(ids & ids_of(k) for k in EXCLUDE[size])
        print(name,read(DATA/f'{name}.json')['sha256'],flush=True)


def compute():
    plan=read(PLAN)
    datasets=[MazeSet(n) for n in [*plan['exploratory'],*plan['confirmatory']]]
    save(EXTRA/'design.json',{'protocol_sha256':sha(PLAN),'tests':{d.name:d.meta['sha256'] for d in datasets}})
    for seed in plan['seeds']:
        for ds in datasets:
            for r in plan['horizons']:
                if ds.name in plan['exploratory'] and r<=32:
                    original=ROOT/'evaluations/F4-graph'/f'seed_{seed}'/ds.name/f'r{r}'/'summary.json'
                    assert read(original)['test_sha256']==ds.meta['sha256']
                    continue
                evaluate('F4-graph',seed,ds,r,64,output_root=EXTRA)
    summarize()


def summarize():
    plan=read(PLAN)
    rows=[]
    bins=[]
    for size in plan['sizes']:
        for name in [f'dfs{size}',f'fresh{size}']:
            data=MazeSet(name)
            truth=data.y.astype(bool)
            lengths=data.data['length']
            for r in plan['horizons']:
                for seed in plan['seeds']:
                    root=ROOT if name.startswith('dfs') and r<=32 else EXTRA
                    path=root/'evaluations/F4-graph'/f'seed_{seed}'/name/f'r{r}'/'summary.json'
                    if not path.exists():
                        continue
                    row=read(path)
                    assert sha(path.with_name('objects.npz'))==row['objects_sha256']
                    with np.load(path.with_name('objects.npz')) as f:
                        assert np.array_equal(f['ids'],data.ids) and np.array_equal(f['length'],lengths)
                        assert np.array_equal(f['start'],data.data['start']) and np.array_equal(f['goal'],data.data['goal'])
                        pred=np.unpackbits(f['pred_mask'],axis=1,count=size**2).astype(bool)
                        solved=np.all(pred==truth,axis=1)
                        assert np.array_equal(solved,f['solved']) and int(solved.sum())==row['solved_n']
                        counts=[(pred&truth).sum(1),(pred&~truth).sum(1),(~pred&truth).sum(1)]
                        for key,full in zip(('tp','fp','fn'),counts):
                            assert np.array_equal(f[key],full) and int(full.sum())==row[key]
                    groups=[('1–4',1,4),('5–8',5,8),('9–16',9,16),('17–32',17,32),('33+',33,999)]
                    if size>8:
                        groups.extend([('33–64',33,64),('65–128',65,128),('129+',129,999)])
                    for label,lo,hi in groups:
                        selected=(lengths>=lo)&(lengths<=hi)
                        num=int(selected.sum())
                        tp,fp,fn=(int(v[selected].sum()) for v in counts)
                        hits=int(solved[selected].sum())
                        bins.append(dict(method='F4-graph',seed=seed,test=name,size=size,r=r,length_bin=label,objects=num,
                                solved_n=hits,solved_pct=100*hits/num if num else None,tp=tp,fp=fp,fn=fn,
                                vertex_f1=2*tp/(2*tp+fp+fn) if num else None))
                    row['objects_path']=str(path.with_name('objects.npz'))
                    row['sample']='fresh' if name.startswith('fresh') else 'original'
                    rows.append({k:v for k,v in row.items() if k not in ('reference_check','length_weights')})
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv('horizons_per_seed.csv',rows)
    write_csv('horizons_length_bins.csv',bins)
    aggregates=[]
    contrasts=[]
    sections=['# Увеличение горизонта F4 до 64, 128 и 256','',
             'Веса F4 обучены на DFS 8×8 при r=16. В каждой ячейке средний процент полностью решённых лабиринтов и выборочное SD по пяти seed. Для каждого размера и выборки использованы 1 000 общих объектов.','']
    for sample,prefix,title in [('original','dfs','Исходные тесты, дополнительный анализ'),('fresh','fresh','Независимые подтверждающие тесты DFS')]:
        sections.extend(['## '+title,'','| Размер | r16 | r32 | r64 | r128 | r256 |','|---|---:|---:|---:|---:|---:|'])
        for size in plan['sizes']:
            line=[f'{size}×{size}']
            by={}
            for r in plan['horizons']:
                items=[a for a in rows if a['test']==prefix+str(size) and a['eval_horizon']==r]
                by[r]={a['seed']:a for a in items}
                if len(items)!=5:
                    line.append('в работе')
                    continue
                a=dict(sample=sample,test=prefix+str(size),size=size,objects=1000,n_seeds=len(items),eval_horizon=r,
                       method='F4-graph',train_size=8,train_horizon=16,generator='dfs',format='graph',source=items[0]['source'])
                for stat in ('solved_pct','vertex_f1'):
                    a[stat+'_mean'],a[stat+'_sd']=mean_sd(x[stat] for x in items)
                aggregates.append(a)
                line.append(f'{a["solved_pct_mean"]:.2f} ± {a["solved_pct_sd"]:.2f}')
            sections.append('| '+' | '.join(line)+' |')
            for r,base in [(32,16),(64,32),(128,64),(256,128),(64,16),(128,16),(256,16),(128,32),(256,32)]:
                seeds=sorted(by[r].keys() & by[base].keys())
                if not seeds:
                    continue
                c=dict(sample=sample,test=prefix+str(size),size=size,right_r=r,left_r=base,n_seeds=len(seeds),
                       objects=1000,train_size=8,train_horizon=16,source=by[r][seeds[0]]['source'],format='graph',method='F4-graph',generator='dfs')
                for s in seeds:
                    assert by[r][s]['ids_sha256']==by[base][s]['ids_sha256'] and by[r][s]['trainable_sha256']==by[base][s]['trainable_sha256']
                for stat in ('solved_pct','vertex_f1'):
                    ds=[by[r][s][stat]-by[base][s][stat] for s in seeds]
                    mean,sd=mean_sd(ds)
                    margin=T95[len(seeds)]*sd/math.sqrt(len(seeds)) if sd is not None else None
                    c.update({stat+'_diff':mean,stat+'_sd':sd,stat+'_ci_low':mean-margin if margin is not None else None,
                              stat+'_ci_high':mean+margin if margin is not None else None})
                contrasts.append(c)
        sections.append('')
    primary=next((c for c in contrasts if c['sample']=='fresh' and c['size']==16 and c['right_r']==64 and c['left_r']==32 and c['n_seeds']==5),None)
    if primary:
        sections.append(f'На свежих 16×16 заранее выбранная разность r64 − r32 составила {primary["solved_pct_diff"]:+.2f} п. п., 95% ДИ [{primary["solved_pct_ci_low"]:+.2f}, {primary["solved_pct_ci_high"]:+.2f}].')
    write_csv('horizons_aggregate.csv',aggregates)
    write_csv('horizons_paired_differences.csv',contrasts)
    (OUT/'HORIZONS_RU.md').write_text('\n'.join(sections)+'\n')
    save(EXTRA/'verification.json',dict(rows=len(rows),expected=150,all_complete=len(rows)==150,
         additional_gpu_evaluations=len([r for r in rows if r['sample']=='fresh' or r['eval_horizon']>32]),protocol_sha256=sha(PLAN)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','compute','summarize'])
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.phase=='prepare':
        prepare(a.workers)
    elif a.phase=='compute':
        compute()
    else:
        summarize()
