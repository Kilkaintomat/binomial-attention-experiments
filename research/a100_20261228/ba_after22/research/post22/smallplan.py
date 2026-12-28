from base import *
SEEDS=(11,22,33)
def f1():
    picked=read('B6.json')
    if not picked:
        log('F1 · не пройдены условия B, проверка дополнительных настроек')
        from debugplan import retry
        picked=retry()
    if not picked:
        log('F1 · нет допуска после дополнительной отладки');return False
    ref=picked['pick'];cfg=read(folder(ref)/'spec.json')
    conf=dict(steps=12000,lr=cfg['lr'],blocks=cfg['blocks'],dim=cfg['dim'],fmt='facts',mode='F1',bounds=done(ref)['bounds'])
    for method in ['V0','V0+','L','B-lin','B-MLP','extra']:
        for seed in SEEDS:
            z=run(f'F1_{method}_{seed}','tiny.py',5500,seed=seed,method=method,**conf)
            if not z:continue
            b=done(f'F1_V0_{seed}')
            if b:assert b['stream']==z['stream']
    return True
def f2():
    checks=run('F2_cpu','two.py',240,mode='unit')
    if not checks.get('passed'):log('F2 · контроль операторов не прошёл');return
    limits=[(12000,4,256),(24000,4,256),(24000,8,256),(24000,8,384)]
    for steps,blocks,dim in limits:
        cfg=dict(steps=steps,blocks=blocks,dim=dim)
        b=run(f'F2_gate_{steps}_{blocks}_{dim}','two.py',steps*.15+500,mode='fit',method='V0',seed=11,**cfg)
        if b.get('passed'):break
    else:log('F2 · V0 ниже порога 90% на D1–2 после лестницы');return
    methods=['V0','V0+','L','B-lin','B-MLP','extra-lr','ov-own','ov-lr','ov-ladder','kron8','kron32','step','Lm2','Lm4']
    for method in ['ov-lr','kron8','step']:
        gate=run('F2_O1_'+method,'two.py',540,mode='oracle',method=method,level=1)
        if not gate.get('passed'):
            methods.remove(method);log('F2 · O1 < 95% или сбой, пропуск '+method);continue
        for lvl in (2,3,4):run(f'F2_O{lvl}_'+method,'two.py',1200,mode='oracle',method=method,level=lvl)
    for method in methods:
        for seed in SEEDS:
            z=run('F2_'+method+'_'+str(seed),'two.py',steps*.3+500,mode='fit',method=method,seed=seed,**cfg)
            ref=done('F2_V0_'+str(seed))
            if z and ref:assert z['stream']==ref['stream']
def execute():
    if not read('B_end.json') and time.time()<stopat()-88*3600:
        while not read('B_end.json') and time.time()<stopat()-88*3600:time.sleep(20)
    if not read('B2.json'):log('B2 не пройден, малые эксперименты недоступны');return
    if f1():f2()
    else:log('F2 · переход к G по запасному правилу F после неудачи B')
