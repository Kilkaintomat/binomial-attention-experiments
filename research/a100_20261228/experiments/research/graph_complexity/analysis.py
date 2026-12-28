"""Refresh descriptive results using only committed outputs. Safe before models finish."""
from collections import defaultdict, Counter
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'analysis_lib'))
sys.path.insert(0,str(ROOT.parent/'language_transport_20261105'/'code'))
from common import read, rows, atomic
OUT=ROOT/'results';PLOTS=ROOT/'plots'
def table(name,records,columns):
    tmp=OUT/(name+'.partial')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,columns,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    tmp.replace(OUT/(name+'.csv'))
def bins(m):
    return {'depth':m['depth'],'branches':m['branches'],'relation_types':m['relation_types'],
            'distractors':int(math.log2(max(1,m['distractors']))),'density':round(m['density'],2),
            'clustering':round(m['clustering'],1),'topology':m['topology'],'ood_depth':m['depth'] if m.get('ood') else None,
            'dense_matched':str((m['topology'],m['matched_cell'])) if 'matched_cell' in m else None,
            'topology_and_depth':str((m['topology'],m['depth'])),'depth_branch':str((m['depth'],m['branches'])),
            'names':str(m['anonymous']) if 'anonymous' in m else None,'alternative_proofs':m.get('alternative_proofs')}
def run(skip_probes=False):
    OUT.mkdir(exist_ok=True);PLOTS.mkdir(exist_ok=True)
    jobs=read(ROOT/'manifest.json')['jobs']
    events=[]; by_seed=[]; deltas=[]; by_arm=[]; costs=[]; history=[]; vals=[]; pair_condition=[]
    models={}
    for j in jobs:
        path=ROOT/'runs'/j['id']; done=path/'done.json'
        if not done.exists() or j['phase'] in ['smoke','pilot']:continue
        if not skip_probes and not (path/'probes.json').exists() and (ROOT/'probe.py').exists():
            # Only the queue invokes this path while holding the exclusive device lease.
            with (path/'probe.log').open('a') as log:
                subprocess.run([sys.executable,str(ROOT/'probe.py'),j['id']],stdout=log,stderr=subprocess.STDOUT)
        z=read(done);test=rows(path/'test.jsonl')
        by_arm.append(dict(id=j['id'],task=j['task'],seed=j['seed'],method=j['method'],phase=j['phase'],
                           **{k:z[k] for k in ('tokens','seconds','peak_bytes','parameters','examples')},**z['test']))
        if j['phase']!='main':continue
        if j['method']=='binomial' and (path/'matched_compute.json').exists():
            match=read(path/'matched_compute.json')
            baseline=read(path.parent/j['id'].replace('_binomial_','_baseline_')/'done.json')['test']['em']
            costs.append(dict(task=j['task'],seed=j['seed'],baseline_em=baseline,delta=match['em']-baseline,**match))
        for x in rows(path/'training.jsonl')[::25]:
            history.append(dict(task=j['task'],method=j['method'],seed=j['seed'],step=x['step'],loss=x['loss']))
        for file in path.glob('val_*.json'):
            v=read(file);vals.append(dict(task=j['task'],method=j['method'],seed=j['seed'],tokens=v['tokens'],em=v['em'],seconds=v['seconds']))
        models[j['task'],j['seed'],j['method']]={x['id']:x for x in test}
        paired=defaultdict(list)
        for x in test:
            m=x['meta']
            if 'pair' in m:paired[m['pair']].append(x)
        if paired:
            intact=[v for v in paired.values() if len(v)==2]
            pair_condition.append(dict(task=j['task'],method=j['method'],seed=j['seed'],n=len(intact),
                 both_correct=sum(all(z['correct'] for z in v) for v in intact)/max(1,len(intact)),
                 same_prediction=sum(v[0]['prediction']==v[1]['prediction'] for v in intact)/max(1,len(intact))))
    for (task,seed,method),graph in models.items():
        key=(task,seed,'binomial')
        if method!='baseline' or key not in models:continue
        other=models[key];assert set(graph)==set(other)
        cells=defaultdict(list)
        seen_pairs=set()
        for id_,x in graph.items():
            meta=x['meta'];factors=dict(all='overall',**bins(meta))
            if task=='drar' and meta['pair'] not in seen_pairs:
                factors['matched_original']=factors['dense_matched']
                seen_pairs.add(meta['pair'])
            if task=='simplelogic' and meta.get('proof_depth') is not None:
                factors['positive_proof_depth']=meta['proof_depth']
            for kind,v in factors.items():
                if v is not None:cells[kind,v].append((int(x['correct']),int(other[id_]['correct'])))
        for (kind,v),items in cells.items():
            a,b=zip(*items);av=statistics.mean(a);bv=statistics.mean(b)
            by_seed.append(dict(task=task,seed=seed,factor=kind,cell=v,n=len(items),baseline=av,binomial=bv,delta=bv-av))
    grouped=defaultdict(list)
    for x in by_seed:grouped[x['task'],x['factor'],x['cell']].append(x)
    for (t,f,c),v in grouped.items():
        row=dict(task=t,factor=f,cell=c,seeds=len(v),n_per_seed=v[0]['n'])
        for k in ('baseline','binomial','delta'):
            row[k]=statistics.mean(x[k] for x in v)
            row[k+'_sd']=statistics.stdev(x[k] for x in v) if len(v)>1 else None
        deltas.append(row)
    table('runs',by_arm,'id task phase method seed n em answer_loss token_accuracy seconds tokens peak_bytes parameters examples'.split())
    table('by_seed',by_seed,'task seed factor cell n baseline binomial delta'.split())
    table('paired',deltas,'task factor cell seeds n_per_seed baseline baseline_sd binomial binomial_sd delta delta_sd'.split())
    table('matched_compute',costs,'task seed step seconds baseline_seconds relative_gap n em baseline_em delta answer_loss token_accuracy'.split())
    table('counterfactual',pair_condition,'task method seed n both_correct same_prediction'.split())
    state=read(ROOT/'queue'/'state.json') if (ROOT/'queue'/'state.json').exists() else {}
    report=['# Graph complexity — interim results','',f'Queue: {dict(Counter(s["status"] for s in state.values()))}.',
            '', 'Differences are absolute exact-match accuracy, paired on the same examples and seed. SD is across seeds. The test is evaluated at the final update.','']
    for d in deltas:
        if d['factor']=='all':
            report.append(f"- {d['task']}: baseline {d['baseline']:.3f}, binomial {d['binomial']:.3f}, delta {d['delta']:+.3f}, {d['seeds']} seed(s), {d['n_per_seed']} test examples per seed.")
    if not deltas:report.append('No completed main pair. H1, H2 and H3 are open.')
    report+=['','Interpret density at fixed DRAR size/degree/type/length using dense_matched. For H2 compare depth within topology, and for H3 compare Horn premises at fixed depth. Alternative proofs and distractor paths have different semantics. Inspect by_seed.csv, paired.csv, counterfactual.csv, matched_compute.csv and per-run probes.json. Compute comparisons report the actual checkpoint timing mismatch. The ordinary six-layer control is in runs.csv after completion.']
    tmp=OUT/'REPORT.tmp';tmp.write_text('\n'.join(report)+'\n');tmp.replace(OUT/'REPORT.md')
    if not by_arm:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.tight_layout();fig.savefig(PLOTS/(name+'.png'),dpi=160);plt.close(fig)
    for factor,metric,name in [('density','both','accuracy_density'),('depth','both','accuracy_depth'),
            ('branches','both','accuracy_branching'),('relation_types','both','accuracy_relation_types'),
            ('distractors','both','accuracy_distractors_log2'),('clustering','delta','delta_clustering'),
            ('depth','delta','delta_depth'),('ood_depth','both','ood_depth')]:
        fig,ax=plt.subplots(figsize=(8,5));nt=0
        for t in sorted({d['task'] for d in deltas}):
            sub=sorted([d for d in deltas if d['factor']==factor and d['task']==t],key=lambda d:d['cell'])
            if not sub:continue
            for y in (['baseline','binomial'] if metric=='both' else ['delta']):
                ax.errorbar([v['cell'] for v in sub],[v[y] for v in sub],
                        yerr=[v[y+'_sd'] or 0 for v in sub],marker='.',label=t+' '+y);nt+=1
        if nt:ax.legend(fontsize=7);ax.set(xlabel=factor,ylabel='Paired Δ exact match' if metric=='delta' else 'Exact match');save(fig,name)
        else:plt.close(fig)
    for pool,x,y,title in [(history,'step','loss','training_loss'),(vals,'tokens','em','validation_accuracy_tokens'),(vals,'seconds','em','validation_accuracy_training_cost')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for key in sorted({(d['task'],d['method'],d['seed']) for d in pool}):
            sub=sorted([d for d in pool if (d['task'],d['method'],d['seed'])==key],key=lambda v:v[x])
            ax.plot([v[x] for v in sub],[v[y] for v in sub],label='/'.join(map(str,key)),lw=1)
        if pool:ax.legend(fontsize=6,ncol=2);ax.set(xlabel=x,ylabel=y);save(fig,title)
        else:plt.close(fig)
    # Fully crossed branching/depth heatmap belongs to controlled Horn tasks only.
    import ast
    grid={tuple(ast.literal_eval(d['cell'])):d['delta'] for d in deltas if d['task']=='simplelogic' and d['factor']=='depth_branch'}
    if grid:
        hs=sorted({h for h,w in grid});ws=sorted({w for h,w in grid});fig,ax=plt.subplots()
        im=ax.imshow([[grid.get((h,w),float('nan')) for w in ws] for h in hs],aspect='auto',cmap='coolwarm',vmin=-1,vmax=1)
        ax.set_xticks(range(len(ws)),labels=ws);ax.set_yticks(range(len(hs)),labels=hs);ax.set(xlabel='Independent premises',ylabel='Reasoning depth')
        fig.colorbar(im,label='Paired Δ exact match');save(fig,'depth_branch_heatmap')

if __name__=='__main__':
    import fcntl
    OUT.mkdir(exist_ok=True)
    with (OUT/'analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run('--tables-only' in sys.argv)
