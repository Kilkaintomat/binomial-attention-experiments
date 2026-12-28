from base import *
import traceback
SEEDS=[11,22,33]
def decision(tag,msg,**kw):
    log(tag+' · '+msg);put('decision_'+tag+'.json',dict(note=msg,**kw));status()
def safe(name,fn,*a,**kwargs):
    if time.time()>=stopat():raise SystemExit
    try:return fn(*a,**kwargs)
    except Exception as err:
        append('errors.log',traceback.format_exc());decision(name,'сбой ветви '+str(err)[:200]);return {}
def infer(phase,tag):
    est={'A1':27000,'A2':1300,'A3':36500,'D1':27000,'D2':1300,'D3':550,'C':10500}
    return run(phase+'_'+tag,'interventions.py',est[phase],phase=phase,tag=tag)
def a():
    for tag in ('new','pilot'):
        info=done('A4_'+tag)
        if not info.get('selected'):decision('heads_'+tag,'нет доступного набора s(q) от 0,3. Проверяем заранее заданные головы')
    for phase,tag in [('A1','new'),('A2','new'),('A3','new'),('A1','pilot')]:
        safe(phase+'_'+tag,infer,phase,tag)
    safe('A5',run,'A5','probes.py',700)
def cd():
    if run('C_train','adapt.py',22000,kind='C',steps=2000,seed=11):
        safe('C_oracle',infer,'C','base17')
    for seed in [22,33]:
        if run('D_train_'+str(seed),'adapt.py',20000,kind='D',steps=2000,seed=seed):
            if done('A3_new'):safe('D3',infer,'D3',str(seed))
    for seed in [22,33]:
        if done('D_train_'+str(seed)):
            safe('D5',run,'D5_'+str(seed),'probes.py',750,seed=seed)
            safe('D2',infer,'D2',str(seed))
            safe('D1',infer,'D1',str(seed))
def e():
    one=done('A1_new');star=done('A2_new').get('sstar');a3=done('A3_new')
    if not one or not a3 or not done('A2_new'):
        decision('E','часть A не завершилась, переход к F');return
    oracle=one['oracle']['d32']
    if oracle<.9:
        decision('E',f'прямой Oracle D32 = {oracle:.4f} ниже 90%, переходим к F');return
    stats=list(csv.DictReader((folder('A4_new')/'heads.csv').open()))
    accuracy=[statistics.mean(float(v['argmax']) for v in stats if v['kind']==k and int(v['depth'])<=8 and v['order']=='direct' and v['layer']=='11' and v['head']=='1') for k in 'qc']
    base=read(folder('A4_new')/'12_direct.json')['metric']['acc']
    if not ((star is not None and min(accuracy)<star) or a3['one']<=base):
        decision('E','условие недостаточной резкости не выполнено, переход к F');return
    alpha=a3['best']['alpha']
    scores=[]
    for j,lam in enumerate([.1,1.]):
        out=run(f'Epilot{j}','adapt.py',2200,kind='E1',seed=11,lam=lam,steps=150)
        if out:scores.append((out['direct'],lam))
    if not scores:
        decision('E','нет завершённого подбора веса, переходим к F');return
    lam=max(scores)[1]
    decision('E',f'условие пройдено, λ={lam}, α={alpha}',alpha=alpha,lam=lam)
    for seed in SEEDS:
        if seed!=11 and not done('D_train_'+str(seed)):
            decision(f'E_{seed}','нет своего чекпойнта, пропуск всей пары');continue
        for k in ('E0','E1','E2','E3'):
            run(f'{k}_{seed}','adapt.py',14500,kind=k,seed=seed,steps=500,lam=lam,alpha=alpha)
def f():
    import smallplan
    smallplan.execute()
def g():
    runs=[run('G_f4_'+str(s),'mazejob.py',4200,seed=s,kind='graph',steps=30000) for s in (11,23,37,53,71)]
    if not all(runs):decision('G','неполное воспроизведение, проверяем журнал попыток');return
    mean8=statistics.mean(a['exact8'] for a in runs)
    mean12=statistics.mean(a['exact12'] for a in runs)
    match=abs(mean8-.9882)<=.05 and abs(mean12-.2242)<=.05
    decision('G',f'8×8 {mean8:.4f}, 12×12 {mean12:.4f}, воспроизведение {match}',passed=match)
    if not match:
        append('DEVIATIONS.md',f'\nG. Превышен допуск к ноябрьским средним. В этом повторе новые валидационные графы 12×12 и validation 8×8. Сравнение по seed и шагам выбора сохранено в результатах G. Смена выборки ограничивает интерпретацию.\n')
        return
    for task in ('masked','free'):
        for method in ('V0','B-lin'):
            for s in SEEDS:
                run(f'G_{task}_{method}_{s}','mazejob.py',2700,kind=task,method=method,steps=12000,seed=s)
def main():
    for name,fn in [('A',a),('CD',cd),('E',e),('F',f),('G',g)]:
        log('группа '+name);safe(name,fn);status()
if __name__=='__main__':
    try:main()
    finally:
        log('конец окна' if time.time()>=stopat() else 'завершён обход очереди')
        status()
        if Path('report.py').exists():subprocess.run([sys.executable,'-B','report.py'])
