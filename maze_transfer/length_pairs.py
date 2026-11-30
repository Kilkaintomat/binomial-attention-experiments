"""Within-bin comparisons of independent test sets, pairing only model seeds."""
import csv
import math
from collections import defaultdict
from .tables import OUT,T95,mean_sd,write_csv


def run():
    rows=list(csv.DictReader((OUT/'length_bins.csv').open()))
    keyed={(r['method'],r['test'],r['eval_horizon'],r['seed'],r['length_bin']):r for r in rows}
    groups=defaultdict(list)
    for (m,t,h,seed,bin_),right in keyed.items():
        baselines=[]
        if t.startswith('wilson'):
            baselines.append(('generator',f'dfs{right["size"]}'))
        if t in ('dfs12','dfs16','wilson12','wilson16'):
            baselines.append(('size',f'{right["generator"]}8'))
        if t=='dfs16':
            baselines.append(('size','dfs12'))
        if t=='wilson16':
            baselines.append(('size','wilson12'))
        for contrast,baseline in baselines:
            left=keyed.get((m,baseline,h,seed,bin_))
            if left is not None:
                groups[contrast,m,t,h,bin_,baseline].append((right,left))
    out=[]
    for (kind,m,t,h,bin_,baseline),pairs in sorted(groups.items()):
        right,left=pairs[0]
        row=dict(contrast=kind,method=m,eval_horizon=h,right_test=t,left_test=baseline,length_bin=bin_,
             right_objects=int(right['objects_in_bin']),left_objects=int(left['objects_in_bin']),
             n_seeds=len(pairs),paired_by='model seed only; independent mazes',train_size=right['train_size'],
             train_horizon=right['train_horizon'],format=right['format'],source=right['source'])
        for metric in ('solved_pct','vertex_f1'):
            vals=[float(a[metric])-float(b[metric]) for a,b in pairs if a[metric] and b[metric]]
            mean,sd=mean_sd(vals) if vals else (None,None)
            margin=T95[len(vals)]*sd/math.sqrt(len(vals)) if sd is not None else None
            row.update({metric+'_diff':mean,metric+'_sd':sd,metric+'_ci_low':mean-margin if margin is not None else None,
                        metric+'_ci_high':mean+margin if margin is not None else None})
        out.append(row)
    write_csv('length_matched_differences.csv',out)


if __name__=='__main__':
    run()
