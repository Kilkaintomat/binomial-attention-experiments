from common26 import *
import __main__,csv
# The first VT worker was started with the original priority list. Reload the supervisor
# at the stage boundary, retaining both the lock descriptor and the completed VT grid.
if Path(getattr(__main__,'__file__','')).name=='runner26.py' and not getattr(__main__,'ORDER26',None):
    os.set_inheritable(8,True)
    os.execv(sys.executable,[sys.executable,'-Bu',str(HERE/'runner26.py')])
def records26(path):
    with path.open()as f:return list(csv.DictReader(f))
def maze(job,log):
    # Baseline weights, followed by matched training on the shared vocabulary.
    prior=[];pairs=[]
    for old in (True,False):
        for mask in (('masked','free') if old else ('masked','random','free')):
            for seed in SEEDS:
                for method in ('V0','B-lin'):
                    tag=f'2_{"reuse" if old else "fit"}_{mask}_{method}_{seed}'
                    z=job(tag,'maze26.py',4500 if old else 7200,seed=seed,mask=mask,method=method,old=old)
                    if z:(prior if old else pairs).append(z)
    verified=True
    for s in SEEDS:
        run=[m for m in pairs if m['seed']==s]
        verified=verified and len(run)==6 and len({(m['stream'],m['init']) for m in run})==1
    base=[m['short8'] for m in pairs if m['mask']=='masked' and m['method']=='V0']
    passed=verified and len(base)==3 and st.mean(base)>=.9
    put(OUT/'maze_gate.json',dict(paired=verified,short8=base,passed=passed))
    log(f'Maze V0 short {base}, matched time controls {passed}')
    if passed:
        for s in SEEDS:
            duration=read(OUT/f'2_fit_masked_B-lin_{s}'/'done.json')['train_seconds']
            for m in ('V0','L'):
                job(f'2_time_{m}_{s}','maze26.py',7200,seed=s,mask='masked',method=m,old=False,budget=duration)
    allrows=[];paired=[]
    for path in sorted(OUT.glob('2_*/done.json')):
        cfg=read(path.parent/'spec.json')
        for v in records26(path.parent/'metrics.csv'):
            allrows.append(dict(run=cfg['name'],seed=cfg['seed'],mask=cfg['mask'],method=cfg['method'],**v))
    if allrows:table(OUT/'maze.csv',allrows)
    if verified:
        for mask in ('masked','random','free'):
            for split in ('dev8_mix_0','dev8_mix_1','dev12_mix_0','new8_mix_0'):
                for group in ('all','short','long'):
                    for metric in ('exact','f1'):
                        a=[]
                        for m,r in [('V0',1),('B-lin',16)]:
                            a.append([float(next(v[metric] for v in allrows if v['run']==f'2_fit_{mask}_{m}_{s}' and v['condition']==f'{split}_r{r}' and v['point']=='best' and v['group']==group))for s in SEEDS])
                        paired.append(dict(mask=mask,split=split,group=group,metric=metric,baseline=st.mean(a[0]),blin=st.mean(a[1]),**stats26([j-i for i,j in zip(*a)])))
        table(OUT/'maze_paired.csv',paired)

def tiny(job,log):
    lim=OUT/'tiny_deadline.json'
    if not lim.exists():put(lim,dict(end=time.time()+7200))
    end=read(lim)['end'];rows=[];sums=[]
    for s in SEEDS:
        for d in (0,1):
            for nm in ('fixed','random'):
                for nq in (1,4):
                    tag=f'3_d{d}_{nm}_q{nq}_{s}'
                    if time.time()>end and not (OUT/tag/'done.json').exists():continue
                    z=job(tag,'tiny26.py',650,until=end,seed=s,depth=d,names=nm,questions=nq)
                    if z:
                        sums.append(z)
                        rows.extend(dict(run=tag,train_names=nm,train_questions=nq,seed=s,depth=d,**v)for v in records26(OUT/tag/'metrics.csv'))
                        table(OUT/'tiny.csv',rows)
    approved=[]
    for nq in (1,4):
        v=[z for z in sums if z['questions']==nq and z['depth']==1 and z['names']=='random']
        if len(v)==3 and all(z['passed']for z in v):approved.append(nq)
    put(OUT/'tiny_gate.json',dict(planned=24,completed=len(sums),passed_nq=approved,limit_reached=time.time()>=end))
    log('D0/D1 '+str(len(sums))+' runs. Passed '+str(approved))

ARMS=('base','link','link_move')
def train(job,log):
    # Explicit user instruction after launch overrides the earlier conditional gate.
    put(OUT/'stage4_start.json',dict(at=stamp(),policy='always after stage 1',diagnostic=read(OUT/'decision4.json')))
    log('P4 training mandatory after P1. Thresholds for reporting only.')
    fit={}
    for arm in ARMS:
        for s in SEEDS:
            n=f'4_{arm}_{s}'
            z=job(n,'supervised26.py',14400,seed=s,arm=arm,phase='train',steps=500,lam=0. if arm=='base' else 1.)
            if z:fit[arm,s]=z
    verified=len(fit)==9 and all(len({(fit[a,s]['init'],fit[a,s]['stream'])for a in ARMS})==1 for s in SEEDS)
    put(OUT/'stage4_pairs.json',dict(complete=len(fit),verified=verified))
    for phase in ('select','fresh'):
        data={}
        for arm,s in fit:
            n=f'4_{phase}_{arm}_{s}'
            z=job(n,'supervised26.py',2400 if phase=='select' else 8400,seed=s,arm=arm,phase=phase)
            if z:data[arm,s]={(v['mode'],int(v['r']),v['order'],int(v['depth'])):v for v in records26(OUT/n/'metrics.csv')}
        shared={}
        for grid in data.values():
            for (m,r,o,d),v in grid.items():assert shared.setdefault((o,d),v['hash'])==v['hash']
        if phase=='select':
            if not all(('link_move',s) in data for s in SEEDS):
                log('No complete D12 selection, omitting P4 comparisons');return
            score,r,_,m=max((st.mean(float(data['link_move',s][mode,r,'direct',12]['acc'])for s in SEEDS),-r,mode=='raw',mode)for mode in ('raw','top1')for r in RS)
            sel=dict(mode=m,r=-r,d12=score)
            assert read(OUT/'selection4.json',sel)==sel
            put(OUT/'selection4.json',sel);log('P4 selection '+str(sel))
        elif verified and len(data)==9:
            rows=[]
            for o in ('direct','shuffle'):
                for depths in [list(range(1,9)),[16],[32],[16,32]]:
                    for metric in ('acc','all4'):
                        scores=lambda a,m,r:[st.mean(float(data[a,s][m,r,o,d][metric])for d in depths)for s in SEEDS]
                        for a1,m1,r1,a0,m0,r0 in [('link','plain',1,'base','plain',1),('link_move','plain',1,'base','plain',1),('link_move',sel['mode'],sel['r'],'base','plain',1),('link_move',sel['mode'],sel['r'],'link',sel['mode'],sel['r']),('link',sel['mode'],sel['r'],'base',sel['mode'],sel['r'])]:
                            x=scores(a1,m1,r1);y=scores(a0,m0,r0)
                            rows.append(dict(order=o,depth=','.join(map(str,depths)),metric=metric,arm=a1,mode=m1,r=r1,ref=a0,ref_mode=m0,ref_r=r0,value=st.mean(x),control=st.mean(y),**stats26([i-j for i,j in zip(x,y)])))
            table(OUT/'supervised_paired.csv',rows)
        else:log('P4 incomplete, no paired conclusion')
