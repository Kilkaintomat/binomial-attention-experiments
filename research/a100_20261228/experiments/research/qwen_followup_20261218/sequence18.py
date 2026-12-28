"""Autonomous decisions. All inputs to gates live under validation, never test."""
from dispatch18 import *
import statistics,math
from pathlib import Path
SEEDS=(11,22,33)
LRS=(.0003,.001,.003)
MAZE=('nodes','masked','free')
VARIANTS={'vt':('V0','V0+','L','B-lin','B-MLP','extra'),'two':('V0','L','B-lin','B-ov','B-MLP'),
    'step':('V0','B-lin','B-MLP'),'pronto':('V0','V0+','L','B-lin','B-ov','B-MLP','extra')}
VARIANTS['phop']=VARIANTS['pronto']
LEVELS=[(12000,4,256),(24000,4,256),(24000,8,256),(48000,8,384)]
CAP=1
NOISE=None
PENDING={}
DIAGNOSTICS=[]
def skip(task,why):
    event(task,'пропуск · '+why)
def cfg(step,task,method,level,seed=11,tag='',kind='fit',lr=.001):
    steps,blocks,dim=LEVELS[level]
    length={'nodes':64,'masked':581,'free':581,'two':896,'pronto':512,'phop':512}.get(task,544)
    pilot=kind=='pilot'
    duration=int((.16 if length>64 else .045)*(length/544 if length>64 else 1)**1.5*(blocks/4)*(dim/256)**2*(1500 if pilot else steps)+400)
    if kind=='solo':duration=300
    name=f'{task}_{level}_{method}_{kind}_{tag or seed}'
    return dict(name=name,step=step,task=task,method=method,level=level,seed=seed,kind=kind,dim=dim,blocks=blocks,length=length,batch=32,lr=lr,steps=1500 if pilot else steps,pilot=pilot,estimate=duration,script='bench18.py' if kind in ('solo','pack') else 'small18.py')
def path(c):return directory(c['step'])/c['name']
def width(c):
    return min(CAP,1 if c['dim']>256 or c['method'] in ('E','H') else 2 if c['length']>=800 or c['blocks']>4 or c['task'] in ('phop','pronto') else 4)
def grid(step,task,method,level):
    solo=cfg(step,task,method,level,kind='solo')
    timing=batch([solo])[0]
    if not timing:return None
    tests=[cfg(step,task,method,level,tag=str(i),kind='pilot',lr=a) for i,a in enumerate(LRS)]
    results=batch(tests,width(tests[0]))
    if not all(results):skip(solo['name'],'неполная сетка LR');return None
    win=max(zip(LRS,results),key=lambda p:p[1]['val_id'])
    table(directory(step)/(f'lr_{task}_{method}_{level}.csv'),[dict(lr=lr,val_id=o['val_id'],selected=lr==win[0],solo_seconds_step=timing['seconds_step']) for lr,o in zip(LRS,results)])
    return win[0]
def gate(step,task,levels):
    for level in levels:
        if step==8 and time.time()>=read('ladder.json',{}).get('end',1e20):return None
        lr=grid(step,task,'V0',level)
        if not lr:continue
        job=cfg(step,task,'V0',level,lr=lr)
        res=batch([job])[0]
        if not res:continue
        event(task,f"V0 уровень {level}, val-ID {res['val_id']:.4f}, порог {'пройден' if res['passed'] else 'не пройден'}")
        if res['passed']:return (job,res)
    return None
def compare(step,task,base,methods=None):
    job,res=base;level=job['level']
    if not res['passed']:raise ValueError('gate')
    variants=methods or VARIANTS.get(task,('V0','B-lin'))
    records=[];outputs={};jobs={}
    # Repeat vanilla on paired seeds before the other methods. Reuse its exact stage boundaries.
    if 'V0' in variants:
        vanilla=[cfg(step,task,'V0',level,s,lr=job['lr']) for s in SEEDS[1:]]
        for j in vanilla:
            if task not in MAZE:j['bounds']=res['bounds']
        vals=[res]+batch(vanilla,width(job))
        outputs['V0']=vals;jobs['V0']=[job]+vanilla
        if not all(vals):skip(task,'нет полной тройки V0');return outputs,jobs
        if statistics.mean(v['val_id'] for v in vals)<(.5 if task in ('free','masked') else .9):
            skip(task,'средняя точность V0 на трёх seed ниже порога');return outputs,jobs
    for method in variants:
        if method=='V0':continue
        lr=grid(step,task,method,level)
        if not lr:continue
        requests=[]
        for i,s in enumerate(SEEDS):
            j=cfg(step,task,method,level,s,lr=lr)
            if task not in MAZE:j['bounds']=res['bounds']
            if 'V0' in jobs:j['reference']=str(path(jobs['V0'][i]))
            requests.append(j)
        values=batch(requests,width(requests[0]))
        if not all(values):skip(method,'неполная тройка');continue
        outputs[method]=values;jobs[method]=requests
        for i,v in enumerate(values):
            old=outputs.get('V0',[res]*3)[i]
            for metric in ('val_id','val_ood','d16','d32'):
                if v.get(metric) is None or old.get(metric) is None:continue
                delta=v[metric]-old[metric]
                records.append(dict(task=task,method=method,seed=SEEDS[i],metric=metric,control=old[metric],value=v[metric],delta=delta,noise=NOISE,above_noise=NOISE is not None and delta>NOISE))
        if records:table(directory(step)/(task+'_pairs.csv'),records)
    if task in ('vt','two') and 'B-lin' in jobs:
        for j in jobs['B-lin']+jobs.get('B-ov',[]):
            request=dict(name='cpu_'+j['name'],step=step,parent=str(path(j)),script='composition18.py',estimate=1800)
            DIAGNOSTICS.append(cpu_pool.submit(run,request))
    return outputs,jobs
def task_start(step,task,levels):
    base=gate(step,task,levels)
    if not base:
        skip(task,'V0 не прошла порог, сравнения отложены до лестницы')
        if task!='step':PENDING[task]=max(levels)+1
        return None,None
    comp=compare(step,task,base)
    if len(comp[0])<2 and task!='step':PENDING[task]=max(levels)+1
    return base,comp
def big(step,size,kind,seed=11,parent=None,heads=None,coef=0.,tag='',estimate=None):
    steps=2000 if kind=='base' else 500
    seconds=estimate or dict(base=18000,few=2400,frozen=5400,sweep=4200).get(kind,6200)
    return dict(name=f'{size}_{kind}_{seed}'+tag,step=step,script='large18.py',estimate=seconds*(2 if size=='4b' else 1),
          size=size,kind=kind,seed=seed,bs=8 if kind=='few' or size=='4b' else 16,micro=1 if size=='4b' else 2,
          steps=steps,parent=parent,heads={str(i):v for i,v in (heads or {}).items()},alpha=coef)
def run_big(step,size,permit,expand=None,reference=None):
    if reference is None:
        if size in ('2b','17b'):batch([big(step,size,'few')])
        job=big(step,size,'base')
        res=batch([job])[0]
        if not res:return None
        reference=(job,res)
    job,res=reference
    heads=res['candidates']
    event(size,f"val-ID={res['val_id']:.4f}, s={res['sbar']:.5f}, s^16={res['s16']:.5g}, s^32={res['s32']:.5g}")
    ret=dict(reference=reference,heads=heads,winner=None)
    if not heads:skip(size,'нет достаточно резких одношаговых голов, s < 0,5');return ret
    if not res['passed'] or not permit:
        skip(size,'2.3–2.4 закрыты условием VT, шумом или порогом 90%');return ret
    parent=str(path(job))
    sweep=batch([big(step,size,'sweep',parent=parent,heads=heads)])[0]
    if not sweep:return ret
    a=sweep['best'];ret['alpha']=a
    event(size,f'α на val-OOD D=12: {a}')
    modes=['A0',expand] if expand else ['A0','A2','A1','A2-learn']
    seeds=list(SEEDS)
    if size=='4b':
        t=read(path(job)/'speed.json')['projected']
        if t*(1+len(modes)*3/4)>8*3600:seeds=[11];event(size,'прогноз свыше 8 ч, один seed')
    results={};comparison=[]
    for seed in seeds:
        for mode in modes:
            j=big(step,size,mode,seed,parent,heads,a)
            out=batch([j])[0]
            if not out:continue
            results[mode,seed]=out
            if mode!='A0' and ('A0',seed) in results:
                old=results['A0',seed]
                assert old['stream']==out['stream'] and old['init']==out['init']
                for k,v in out['by_depth'].items():
                    delta=v-old['by_depth'][k]
                    comparison.append(dict(mode=mode,seed=seed,depth=k,accuracy=v,control=old['by_depth'][k],delta=delta,noise=NOISE,above_noise=NOISE is not None and delta>NOISE))
                table(directory(step)/(size+'_comparisons.csv'),comparison)
    if NOISE is not None:
        scores={m:statistics.mean(results[m,s]['val_ood']-results['A0',s]['val_ood'] for s in seeds) for m in modes[1:] if all((t,s) in results for t in (m,'A0') for s in seeds)}
        if scores and max(scores.values())>NOISE:ret['winner']=max(scores,key=scores.get)
    ret['results']=results
    return ret
def scale(winning):
    base=winning['reference'];parent=str(path(base[0]));method=winning['winner'];coef=winning['alpha'];heads=winning['heads']
    rows=[]
    for seed in (44,55):
        control=batch([big(7,'2b','A0',seed,parent,heads,coef)])[0]
        out=batch([big(7,'2b',method,seed,parent,heads,coef)])[0]
        if control and out:
            assert control['stream']==out['stream']
            rows.append(dict(mode=method,seed=seed,delta12=out['val_ood']-control['val_ood'],noise=NOISE))
    allheads={k:list(range(8)) for k in (3,7,11,15,19,23)}
    for seed in SEEDS:
        mode='A2' if method=='A2-learn' else method
        out=batch([big(7,'2b',mode,seed,parent,allheads,coef,'_all')])[0]
        if out and ('A0',seed) in winning['results']:
            rows.append(dict(mode='all_'+mode,seed=seed,delta12=out['val_ood']-winning['results']['A0',seed]['val_ood'],noise=NOISE))
    if rows:table(directory(7)/'extended_pairs.csv',rows)
    run_big(7,'4b',True,method)
def forecast(vt):
    if not vt or 'B-lin' not in vt[0] or NOISE is None:return False
    matches=vt[0]
    diffs=[statistics.mean(b[k]-v[k] for b,v in zip(matches['B-lin'],matches['V0'])) for k in ('d16','d32')]
    event('1 → 2',f'Δ на независимой валидации D16 и D32 {diffs}, шум {NOISE}')
    return min(diffs)>NOISE
def sharp(base,comp):
    if not base or not comp or 'B-lin' not in comp[0]:skip(5,'нет базового сравнения VT');return
    s=statistics.mean(v['sbar'] for v in comp[0]['B-lin'])
    gap=statistics.mean(v.get('oracle_gap',0.) for v in comp[0]['B-lin'])
    if s>=.9 and gap<=.05:skip(5,'s и разрыв не требуют проверки');return
    outputs,jobs=comp
    records=[]
    for method in ('T','E','H','O'):
        job,res=base;level=job['level']
        lr=grid(5,'vt',method,level)
        if not lr:continue
        requests=[]
        for i,seed in enumerate(SEEDS):
            j=cfg(5,'vt',method,level,seed,lr=lr);j.update(bounds=res['bounds'],reference=str(path(jobs['V0'][i])))
            requests.append(j)
        for i,v in enumerate(batch(requests,width(requests[0]))):
            if not v:continue
            ctrl=outputs['B-lin'][i]
            for key in ('val_id','val_ood','d16','d32'):
                delta=v[key]-ctrl[key]
                records.append(dict(mode=method,seed=SEEDS[i],metric=key,s=v['sbar'],s16=v['sbar']**16,s32=v['sbar']**32,score=v[key],control=ctrl[key],delta=delta,noise=NOISE,above_noise=NOISE is not None and delta>NOISE))
        if records:table(directory(5)/'sharp.csv',records)
def main():
    global CAP,NOISE,cpu_pool
    assert Path('journal/check2.exit').read_text().strip()=='0'
    cpu_pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    noise=read(directory(0)/'repeat/done.json',{});NOISE=noise.get('noise')
    if NOISE is None:event('шум','нет оценки, условные ветки с порогом шума отключены')
    probe=batch([cfg(0,'vt','B-lin',0,kind='pack')])[0]
    CAP=probe['capacity'] if probe else 1
    event('0',f'упаковка {CAP}, консервативная граница шума {NOISE}')
    status(1,'VT, затем Maze')
    vt,comp=task_start(1,'vt',[0,1,2])
    for task in MAZE:
        base,m=task_start(1,task,[0])
        if not base:
            for later in MAZE[MAZE.index(task)+1:]:
                skip(later,'ожидание воспроизведения предыдущего условия Maze')
                PENDING[later]=0
            break
    full=forecast(comp)
    status(2,'LoRA на всех слоях, отбор голов')
    prime=run_big(2,'2b',full);alt=None
    if full:
        alt=batch([big(2,'17b','frozen')])[0]
        if alt and alt['candidates'] and prime and not prime['heads']:
            run_big('2_control','17b',True)
    else:skip('2.3–2.5','условие для полной ветки шага 2 не выполнено')
    status(4,'VT с двумя отношениями')
    task_start(4,'two',[0])
    status(5,'Резкость внимания VT')
    sharp(vt,comp)
    if vt and comp and 'B-lin' in comp[0]:
        for task in ('pronto','phop'):task_start(6,task,[0])
    else:skip(6,'нет прошедшего порог VT')
    status(7,'Масштаб или контроль')
    if prime and prime['heads'] and prime['winner']:scale(prime)
    elif alt and alt['candidates']:run_big(7,'17b',True)
    else:skip(7,'нет выигрыша выше шума и подтверждённых кандидатов контроля')
    status(3,'Исправленный StepGame')
    task_start(3,'step',[0])
    status(8,'Лестница обучаемости')
    late=[];start=time.time();blocked=False
    if not Path('ladder.json').exists():put('ladder.json',dict(end=start+43200))
    for task,first in PENDING.items():
        if time.time()-start>43200:
            event(8,'исчерпаны 12 часов лестницы, ожидает '+task);continue
        if blocked and task in MAZE:skip(task,'предыдущий формат Maze не выучен');continue
        base=gate(8,task,range(first,4))
        if base:late.append((task,base))
        else:
            if task in MAZE:blocked=True
            skip(task,'лестница закончена без прохождения ворот')
    for task,base in late:compare('8_compare',task,base)
    for job in DIAGNOSTICS:job.result()
    cpu_pool.shutdown()
    status('завершено','см. таблицы и журнал отклонений, test закрыт')
    put('finished.json',dict(at=now(),noise=NOISE,capacity=CAP))
