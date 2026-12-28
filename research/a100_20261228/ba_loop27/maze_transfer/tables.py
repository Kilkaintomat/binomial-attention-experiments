"""Rebuild paired seed-level statistics and length bins from verified object arrays."""
import csv
import itertools
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
from .restore import ROOT, read, save, sha

OUT=Path('results/maze_transfer_20261130')
T95={2:12.7062047364,3:4.3026527297,4:3.1824463053,5:2.7764451052}
KEYS=('method','train_size','train_count','train_generator','format','train_horizon','source','test','generator','size','eval_horizon','objects','ids_sha256')
RATES=('solved_pct','vertex_f1')


def write_csv(name,rows):
    if not rows:
        return
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def mean_sd(values):
    values=list(values)
    return stats.mean(values),stats.stdev(values) if len(values)>1 else None


def collect():
    per_seed=[]
    bins=[]
    archive=[]
    for path in sorted((ROOT/'evaluations').glob('*/*/*/*/summary.json')):
        row=read(path)
        objects=path.with_name('objects.npz')
        assert sha(objects)==row['objects_sha256']
        with np.load(objects) as f:
            lengths,solved,tp,fp,fn=[f[k] for k in ('length','solved','tp','fp','fn')]
            assert len(set(f['ids'].tolist()))==row['objects'] and int(solved.sum())==row['solved_n']
            assert (int(tp.sum()),int(fp.sum()),int(fn.sum()))==(row['tp'],row['fp'],row['fn'])
        per_seed.append({k:v for k,v in row.items() if k not in ('reference_check','length_weights')})
        archive.append({'path':str(objects),'sha256':row['objects_sha256'],'method':row['method'],'seed':row['seed'],
                        'test':row['test'],'r':row['eval_horizon']})
        ranges=[('1–4',1,4),('5–8',5,8),('9–16',9,16),('17–32',17,32),('33+',33,999)]
        if row['size']>8:
            ranges.extend([('33–64',33,64),('65–128',65,128),('129+',129,999)])
        for label,lo,hi in ranges:
            mask=(lengths>=lo)&(lengths<=hi)
            count=int(mask.sum())
            t,p,n=(int(a[mask].sum()) for a in (tp,fp,fn))
            good=int(solved[mask].sum())
            bins.append({**{k:row[k] for k in KEYS},'seed':row['seed'],'length_bin':label,'objects_in_bin':count,
                        'solved_n':good,'solved_pct':100*good/count if count else None,
                        'vertex_f1':2*t/(2*t+p+n) if count else None,'tp':t,'fp':p,'fn':n})
    return per_seed,bins,archive


def pairs(rows):
    index={(r['method'],r['test'],r['eval_horizon'],r['seed']):r for r in rows}
    counterpart={'MAGNA-graph':'F4-graph','Diffuser-seq':'F4-seq','F4-mix':'F4-pool8'}
    groups=defaultdict(list)
    for (method,test,h,seed),right in index.items():
        candidates=[]
        if h==32:
            candidates.append(('horizon',method,test,16))
        if method in counterpart:
            candidates.append(('model',counterpart[method],test,h))
        if test.startswith('wilson'):
            candidates.append(('generator',method,'dfs'+str(right['size']),h))
        if test in ('dfs12','dfs16','wilson12','wilson16'):
            candidates.append(('size',method,right['generator']+'8',h))
        for typ,m,s,r in candidates:
            left=index.get((m,s,r,seed))
            if left is None:
                continue
            if test==s:
                assert left['ids_sha256']==right['ids_sha256']
            if typ=='model' and method=='Diffuser-seq':
                assert left['mask_sha256']==right['mask_sha256']
            groups[typ,method,test,h,m,s,r].append((right,left))
    out=[]
    for key,rows in sorted(groups.items()):
        typ,m,s,h,l,ls,lh=key
        row={'contrast':typ,'right_method':m,'right_test':s,'right_r':h,'left_method':l,'left_test':ls,'left_r':lh,
             'paired_by':'seed and fixed IDs' if s==ls else 'seed only','n_seeds':len(rows),
             'objects_each_test':rows[0][0]['objects'],'right_train_size':rows[0][0]['train_size'],
             'left_train_size':rows[0][1]['train_size'],'right_test_size':rows[0][0]['size'],'left_test_size':rows[0][1]['size'],
             'right_format':rows[0][0]['format'],'left_format':rows[0][1]['format'],
             'right_train_horizon':rows[0][0]['train_horizon'],'left_train_horizon':rows[0][1]['train_horizon'],
             'right_generator':rows[0][0]['generator'],'left_generator':rows[0][1]['generator'],
             'right_source':rows[0][0]['source'],'left_source':rows[0][1]['source']}
        for rate in RATES:
            diffs=[a[rate]-b[rate] for a,b in rows]
            mean,sd=mean_sd(diffs)
            margin=T95[len(rows)]*sd/math.sqrt(len(rows)) if sd is not None else None
            row.update({rate+'_diff':mean,rate+'_sd':sd,rate+'_ci_low':mean-margin if margin is not None else None,
                        rate+'_ci_high':mean+margin if margin is not None else None})
            for (a,_),d in zip(rows,diffs):
                row[f'{rate}_seed_{a["seed"]}']=d
        out.append(row)
    return out


def summarize():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,bins,archive=collect()
    write_csv('per_seed.csv',rows)
    write_csv('length_bins.csv',bins)
    write_csv('object_archives.csv',archive)
    contrasts=pairs(rows)
    write_csv('paired_differences.csv',contrasts)
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in KEYS)].append(row)
    aggregate=[]
    for key,items in sorted(groups.items()):
        row=dict(zip(KEYS,key))
        row['n_seeds']=len(items)
        for name in RATES:
            row[name+'_mean'],row[name+'_sd']=mean_sd(i[name] for i in items)
        aggregate.append(row)
    write_csv('aggregate.csv',aggregate)
    groups=defaultdict(list)
    for b in bins:
        groups[tuple(b[k] for k in (*KEYS,'length_bin'))].append(b)
    length_summary=[]
    for key,items in groups.items():
        row=dict(zip((*KEYS,'length_bin'),key))
        counts={b['objects_in_bin'] for b in items}
        assert len(counts)==1
        row.update(n_seeds=len(items),unique_mazes=counts.pop(),solved_seed_maze_total=sum(b['solved_n'] for b in items))
        for rate in RATES:
            vals=[b[rate] for b in items if b[rate] is not None]
            row[rate+'_mean'],row[rate+'_sd']=mean_sd(vals) if vals else (None,None)
        length_summary.append(row)
    write_csv('length_bins_summary.csv',length_summary)
    if len([x for x in rows if x['method']=='F4-graph' and x['test'] in ('dfs8','dfs12','dfs16')])==30:
        lines=['# Перенос F4 на DFS без дообучения','',
               'Ноябрьские веса пяти seed. Обучение на 10 000 DFS 8×8, горизонт 16. На каждом размере 1 000 общих для всех seed тестовых лабиринтов. Solved дан в процентах со стандартным отклонением по seed. Разность r32 − r16 дана в процентных пунктах с парным 95%-м t-интервалом. Vertex F1 усреднён по seed.','',
               '| Размер | Solved r16, % | Solved r32, % | Разность, п. п. [95% ДИ] | Vertex F1 r16 / r32 |',
               '|---|---:|---:|---:|---:|']
        for size in (8,12,16):
            sel=[x for x in aggregate if x['method']=='F4-graph' and x['test']==f'dfs{size}']
            a,b=sorted(sel,key=lambda r:r['eval_horizon'])
            d=next(x for x in contrasts if x['contrast']=='horizon' and x['right_method']=='F4-graph' and x['right_test']==f'dfs{size}')
            lines.append(f'| {size}×{size} | {a["solved_pct_mean"]:.2f} ± {a["solved_pct_sd"]:.2f} | {b["solved_pct_mean"]:.2f} ± {b["solved_pct_sd"]:.2f} | {d["solved_pct_diff"]:+.2f} [{d["solved_pct_ci_low"]:+.2f}, {d["solved_pct_ci_high"]:+.2f}] | {a["vertex_f1_mean"]:.4f} / {b["vertex_f1_mean"]:.4f} |')
        (OUT/'F4_TRANSFER_RU.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    summarize()
