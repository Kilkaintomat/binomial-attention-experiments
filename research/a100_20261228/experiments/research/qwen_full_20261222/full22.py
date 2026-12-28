"""Predeclared groups, materialised in PLAN.csv. Run independently if a baseline does not learn."""
from dispatch18 import *
import statistics, math
from start22 import SRC
SEEDS=(11,22,33)
LRS=(.0003,.001,.003)
LEVELS=((12000,4,256),(24000,4,256),(24000,8,256),(48000,8,384))
OLD={'11':[1]}
METH=('V0','B-lin','L','V0+','B-MLP','extra','B-ov')
MAZE=('nodes','free','masked')
PLAN=[]
def add(label,kind,**kw):
    PLAN.append(dict(label=label,kind=kind,**kw))
def suites():
    add('replay','legacy')
    for pad in ['memorize','short','masked','dense']:add('vt_'+pad,'debug',pad=pad)
    add('2b_oracle','diagnostics',modes=['pilot','oracle','frozen','random'])
    add('vt','models',task='vt',methods=METH)
    add('vt_timing','timing')
    add('2b_main','adapt',size='2b',modes=['A0','A2','A1','A2-learn'])
    add('november_F4','f4')
    add('2b_curves','diagnostics',modes=['r','robust'])
    add('vt_sharp','models',task='vt',methods=['T','E','H','O'],reference='vt')
    add('two','models',task='two',methods=['V0','B-lin','B-ov','B-MLP','L'])
    for task in ('nodes','masked','free'):add(task,'models',task=task,methods=['V0','B-lin','L','B-MLP'])
    add('fullvt','models',task='fullvt',methods=['V0','B-lin','L','B-MLP'])
    add('17b_control','pretrained',size='17b')
    for t in ['pronto','phop','step','clutrr']:
        add(t,'models',task=t,methods=METH if t in ('pronto','phop') else ['V0','B-lin','B-MLP','L'])
    add('2b_pilot_full','original',size='2b',modes=['D0','D-transfer','D-scale'])
    add('2b_controls','adapt',size='2b',modes=['A0q','A0vo','A2-zero','scale-zero'])
    add('2b_scale','scale',size='2b')
    add('4b_scale','pretrained',size='4b')
    for t in ['fullvt','pronto','phop','step','clutrr','masked','free','doors']:
        add('hybrid_'+t,'models',arch='hybrid',task=t,methods=['V0','B-lin'])
    add('17b_main','adapt',size='17b',modes=['A0','A2','A1','A2-learn'])
    add('2b_seeds','morebases',size='2b')
    for t in ('fullvt','free'):
        add('last_'+t,'models',task=t,arch='hybrid',scope='last',methods=['B-lin'],reference='hybrid_'+t)
    for t in ('vt','two','pronto','phop','masked','free'):
        add('ladder_'+t,'ladder',task=t)
suites()
# Give each independent family a full run before spending time on extra ablations.
order=['replay','vt_memorize','vt_short','vt_masked','vt_dense','2b_oracle','vt','2b_main','november_F4','2b_curves','nodes','masked','free','fullvt','two','pronto','phop','step','clutrr','vt_sharp','vt_timing','17b_control','hybrid_fullvt','2b_pilot_full','hybrid_pronto','hybrid_phop','hybrid_step','hybrid_clutrr','2b_controls','2b_scale','4b_scale','17b_main','2b_seeds']
PLAN.sort(key=lambda c:order.index(c['label']) if c['label'] in order else 99)
def plan():
    first=directory('2')/'2b_alpha'
    st='complete' if (first/'done.json').exists() else 'partial' if (first/'failed.json').exists() else 'running' if (first/'spec.json').exists() else 'pending'
    out=[dict(priority=0,group='2b_alpha',kind='sweep',task='2b',methods='α = 0 0.1 0.25 0.5 1',architecture='Qwen3.5-2B',scope='L11 H1',status=st)]
    for i,c in enumerate(PLAN):
        arch=c.get('arch',{'2b':'Qwen3.5-2B','17b':'Qwen3-1.7B','4b':'Qwen3.5-4B-Base'}.get(c.get('size'),'Qwen3.5-2B' if c['kind']=='diagnostics' else 'archive' if c['kind']=='legacy' else 'standard'))
        out.append(dict(priority=i+1,group=c['label'],kind=c['kind'],task=c.get('task',c.get('size',c['label'])),methods=' '.join(c.get('methods',c.get('modes',[]))),architecture=arch,scope=c.get('scope',''),status=read(Path('journal')/(c['label']+'.json'),{}).get('status','pending')))
    table('PLAN.csv',out)
def path(c):return directory(c['step'])/c['name']
def complete(c):return read(path(c)/'done.json')
def single(c):return batch([c])[0]
def traincfg(group,t,method,level=0,arch='standard',kind='fit',seed=11,lr=.0003,scope='both',label=''):
    steps,blocks,dim=LEVELS[level];hy=arch=='hybrid'
    if hy:blocks=8;dim=128
    pad='compact' if t in ('vt','step','two') else 'dense'
    n=dict(nodes=64,doors=581,masked=581,free=581,two=1152,pronto=512,phop=512).get(t,544)
    if kind=='pilot':steps=1500
    estimate=500 if kind=='solo' else int((1.1 if hy else .18 if t not in ('vt','step') else .055)*(steps if hy else (blocks/4)*(dim/256)**2*steps)+500)
    if method=='E':estimate*=2
    return dict(name=f'{method}_{kind}_{label or seed}',task=t,method=method,level=level,seed=seed,kind=kind,dim=dim,blocks=blocks,length=n,batch=32,lr=lr,steps=steps,pilot=kind=='pilot',estimate=estimate,arch=arch,scope=scope,padding=pad,step=group,script='bench22.py' if kind=='solo' else 'small22.py')
def controls(c):
    t=c['task'];tag=c['label'];ref=c.get('reference',tag);arch=c.get('arch','standard')
    level=c.get('level',0);scope=c.get('scope','both')
    group=directory(tag)
    results=[];runinfo=[];conf=[]
    def baseline(seed):return directory(ref)/f'V0_fit_{seed}'
    for method in c['methods']:
        def make(**kw):return traincfg(tag,t,method,level,arch,scope=scope,**kw)
        w=1 if t in ('masked','free') or level>=2 or method=='E' or arch=='hybrid' else 2
        solo=single(make(kind='solo'))
        pilot=[make(kind='pilot',lr=lr,label=str(i)) for i,lr in enumerate(LRS)]
        vals=batch(pilot,w)
        good=[(j,v) for j,v in zip(pilot,vals) if v]
        lr=max(good,key=lambda q:q[1]['val_id'])[0]['lr'] if good else LRS[0]
        if not good:event(tag+' '+method,'нет завершённого подбора, используем предварительно заданный LR 0,0003')
        for a,v in good:conf.append(dict(method=method,lr=a['lr'],val_id=v['val_id'],selected=a['lr']==lr))
        if conf:table(group/'lr.csv',conf)
        jobs=[]
        for seed in c.get('seeds',(11,23,37) if t in MAZE else SEEDS):
            j=make(seed=seed,lr=lr)
            b=read(baseline(seed)/'done.json')
            if method!='V0' and b:
                j['reference']=str(baseline(seed))
                if t not in MAZE:j['bounds']=b['bounds']
            jobs.append(j)
        if method=='V0':
            first=single(jobs[0])
            if first and t not in MAZE:
                for j in jobs[1:]:j['bounds']=first['bounds']
            outs=[first]+batch(jobs[1:],w)
        else:outs=batch(jobs,w)
        for j,v in zip(jobs,outs):
            if not v:continue
            seed=j['seed'];b=read(baseline(seed)/'done.json')
            runinfo.append(dict(method=method,seed=seed,steps=v['steps'],params=v['parameters'],val_id=v['val_id'],d12=v['val_ood'],d16=v['d16'],d32=v['d32'],r=v['r'],L=v['L'],s=v['sbar'],oracle_gap=v['oracle_gap'],solo_seconds_step=solo.get('seconds_step') if solo else None,control_pass=bool(b and b['passed'])))
            if method!='V0' and b:
                assert b['stream']==v['stream'],'stream mismatch'
                for metric in ('val_id','val_ood','d16','d32','maze12'):
                    if b.get(metric)==None or v.get(metric)==None:continue
                    results.append(dict(method=method,seed=seed,metric=metric,baseline=b[metric],score=v[metric],delta_pp=100*(v[metric]-b[metric]),gate=b['passed'],same_init=v['init']==b['init']))
            if t in ('vt','two') and method in ('B-lin','B-ov') and level==0:
                cpu=dict(name='cpu_'+j['name'],parent=str(path(j)),step=tag,script='composition22.py',estimate=3600)
                background.append(pool.submit(run,cpu))
        if runinfo:table(group/'summary.csv',runinfo)
        if results:
            table(group/'pairs.csv',results)
            summarize(results,group)
def summarize(results,d):
    out=[]
    noise=read('../qwen_followup_20261218/results/20261218_0/repeat/done.json',{}).get('noise')
    noise_pp=None if noise is None else 100*noise
    for m,k in sorted(set((r['method'],r['metric']) for r in results)):
        rows=[r for r in results if r['method']==m and r['metric']==k]
        z=[r['delta_pp'] for r in rows];n=len(z);avg=statistics.mean(z)
        ci={3:4.30265273,4:3.182446,5:2.776445}.get(n,0)*statistics.stdev(z)/math.sqrt(n) if n>=3 else None
        out.append(dict(method=m,metric=k,n=n,delta_pp=avg,lower95=avg-ci if ci is not None else None,upper95=avg+ci if ci is not None else None,repeat_noise_pp=noise_pp,above_repeat=avg>noise_pp if noise_pp is not None else None,diagnostic_only=not(n>=3 and all(r['gate'] for r in rows)),val_threshold_met=bool(k in ('16','32','d16','d32') and avg>=5 and ci is not None and avg-ci>0 and all(r['gate'] for r in rows))))
    if out:table(d/'intervals.csv',out)
def big(tag,size,kind,seed=11,parent=None,heads=None,a=0.,extra='',**kwargs):
    estimate=dict(frozen=4500,base=19500,sweep=3600,diagnostic=3400,few=1900).get(kind,6600)
    j=dict(step=tag,size=size,name=size+'_'+kind+'_'+str(seed)+extra,script='big22.py',kind=kind,seed=seed,bs=8 if size!='2b' else 16,micro=1 if size=='4b' else 2,steps=2000 if kind=='base' else 500,parent=str(parent) if parent else None,heads=heads or {},alpha=a,estimate=estimate*(2 if size=='4b' else 1))
    j.update(kwargs);return j
def basepath(size):
    if size=='2b':return Path(SRC)
    return directory('17b_control' if size=='17b' else '4b_scale')/f'{size}_base_11'
def select(size):
    parent=basepath(size)
    z=read(parent/'done.json')
    if not z:raise RuntimeError('не завершена базовая LoRA '+size)
    heads=z['candidates']
    if not heads:
        rows=list(csv.DictReader((parent/'after/heads.csv').open()))
        best=max(rows,key=lambda r:float(r['s']))
        heads={best['layer']:[int(best['head'])]}
        event(size,'нет головы выше порога, диагностический выбор максимума s')
    return heads
def alpha(size):
    folder=directory('2')/'2b_alpha' if size=='2b' else basepath(size).parent/(size+'_sweep_11')
    z=read(folder/'done.json')
    if not z:raise RuntimeError('нет результатов перебора α для '+size)
    return z['best_positive']
def adapt(tag,size,modes,seeds=SEEDS,allheads=False):
    parent=basepath(size);heads=select(size)
    if allheads:
        heads={}
        for r in csv.DictReader((parent/'after/heads.csv').open()):heads.setdefault(r['layer'],[]).append(int(r['head']))
    a=alpha(size);results=[]
    for seed in seeds:
        for mode in modes:
            j=big(tag,size,mode,seed,parent,heads,a if mode not in ('A0','A0vo','A0q','A2-zero','scale-zero') else 0.,extra='_all' if allheads else '')
            if allheads:j['allheads_control']=best2()
            v=single(j)
            if not v:continue
            if mode=='A0':continue
            label='2b_main' if tag in ('2b_controls','2b_all') else tag
            b=read(directory(label)/f'{size}_A0_{seed}'/'done.json')
            if not b:continue
            assert v['stream']==b['stream'] and v['init']==b['init']
            def vals(q):
                return {**q['by_depth'],'ID':q['val_id']}
            for d,k in vals(v).items():
                old=vals(b)[d]
                results.append(dict(method=mode,seed=seed,metric=d,score=k,baseline=old,delta_pp=100*(k-old),gate=b['passed']))
            table(directory(tag)/'pairs.csv',results);summarize(results,directory(tag))
def paired_controls():
    rows=[]
    for a,b in [('A1','A0vo'),('A2','A0q'),('A2-learn','A0q'),('A2-zero','scale-zero'),('A2-zero','A0q')]:
        for seed in SEEDS:
            def get(k):
                group='2b_main' if k in ('A1','A2','A2-learn') else '2b_controls'
                return read(directory(group)/f'2b_{k}_{seed}'/'done.json')
            v,u=get(a),get(b)
            if not v or not u:continue
            assert v['stream']==u['stream'] and v['init']==u['init']
            for key,val in {**v['by_depth'],'ID':v['val_id']}.items():
                ref=u['val_id'] if key=='ID' else u['by_depth'][key]
                rows.append(dict(method=a+' vs '+b,seed=seed,metric=key,baseline=ref,score=val,delta_pp=100*(val-ref),gate=u['passed'],parameters=v['parameters'],reference_parameters=u['parameters']))
    if rows:
        d=directory('2b_controls')/'matched';table(d/'pairs.csv',rows);summarize(rows,d)
def best2():
    ranks=[]
    for mode in ('A2','A1','A2-learn'):
        rows=[read(directory('2b_main')/f'2b_{mode}_{s}'/'done.json') for s in SEEDS]
        if all(rows):ranks.append((statistics.mean(v['val_ood'] for v in rows),mode))
    if not ranks:
        event('scale','неполные тройки, диагностический режим A2');return 'A2'
    return max(ranks)[1]
def match_compute(tag):
    d=directory('vt')
    base=read(d/'V0_solo_11'/'done.json')
    if not base:raise RuntimeError('нет измерения V0')
    rows=[]
    for method in ['B-lin','L','B-MLP']:
        solo=read(d/f'{method}_solo_11'/'done.json')
        if not solo:continue
        ratio=solo['seconds_step']/base['seconds_step']
        steps=round(12000*ratio)
        for seed in SEEDS:
            v=read(d/f'V0_fit_{seed}'/'done.json')
            z=read(d/f'{method}_fit_{seed}'/'done.json')
            j=read(d/f'V0_fit_{seed}'/'spec.json')
            if not v or not z:continue
            j.update(name=f'V0_like_{method}_{seed}',step=tag,steps=steps,estimate=int(steps*.08+500),bounds=[round(k*steps/12000) for k in v['bounds']])
            if 'reference' in j:del j['reference']
            alt=single(j)
            if alt:
                for m in ['val_id','val_ood','d16','d32']:
                    rows.append(dict(method=method,seed=seed,metric=m,method_steps=12000,base_steps=steps,solo_ratio=ratio,base=alt[m],score=z[m],delta_pp=100*(z[m]-alt[m]),gate=alt['passed']))
                table(directory(tag)/'pairs.csv',rows);summarize(rows,directory(tag))
def run_group(c):
    k=c['kind'];tag=c['label'];size=c.get('size','2b')
    if k=='legacy':
        single(dict(step=tag,name='december',script='legacywrap.py',estimate=3800));return
    if k=='debug':
        m=c['pad'];conf=traincfg(tag,'vt','V0')
        if m=='short':conf['length']=35
        conf.update(debug=m,padding='compact' if m=='memorize' else 'masked' if m=='masked' else 'dense',steps=2000,lr=.001,bounds=[2001,2002])
        single(conf);return
    if k=='models':controls(c);return
    if k=='timing':
        match_compute(tag);return
    if k=='f4':
        pairs=[]
        for seed in (11,23,37):
            done={}
            for r in (1,16):
                done[r]=single(dict(step=tag,name=f'h{r}_s{seed}',r=r,seed=seed,steps=30000,estimate=3000,script='f422.py'))
            if not all(done.values()):continue
            assert done[1]['stream']==done[16]['stream']
            def fixed(r):
                return next(z for z in csv.DictReader((directory(tag)/f'h{r}_s{seed}'/'curve.csv').open()) if int(z['r'])==r)
            ref,alt=fixed(1),fixed(16)
            for metric in ('exact','retarget','both','f1'):
                a,b=float(ref[metric]),float(alt[metric])
                pairs.append(dict(method='F4 h16',metric=metric,seed=seed,baseline=a,score=b,delta_pp=100*(b-a),gate=done[1]['passed']))
            table(directory(tag)/'pairs.csv',pairs);summarize(pairs,directory(tag))
        return
    if k=='diagnostics':
        for mode in c['modes']:
            heads={'15':[5],'11':[4]} if mode in ('pilot','frozen','oracle') else {'15':[1],'11':[6]} if mode=='random' else OLD
            r=4
            if mode=='robust':
                prev=read(directory(tag)/'2b_diagnostic_11_r'/'done.json')
                r=prev['r'] if prev and prev['r']>1 else 4
            single(big(tag,'2b','diagnostic',parent=SRC,heads=heads,extra='_'+mode,mode=mode,r=r,a=alpha('2b') if mode in ('r','robust') else 1.))
        return
    if k=='original':
        rows=[]
        for seed in SEEDS:
            base=None
            for mode in c['modes']:
                j=big(tag,'2b',mode,seed,heads={'15':[5],'11':[4]},steps=2000,from_scratch=True)
                j['estimate']=19500
                v=single(j)
                if not v:continue
                if mode=='D0':base=v;continue
                if not base:continue
                assert v['init']==base['init'] and v['stream']==base['stream']
                for key,ref in {**base['by_depth'],'ID':base['val_id']}.items():
                    val=v['val_id'] if key=='ID' else v['by_depth'][key]
                    rows.append(dict(method=mode,seed=seed,metric=key,baseline=ref,score=val,delta_pp=100*(val-ref),gate=base['passed'],parameters=v['parameters']))
                table(directory(tag)/'pairs.csv',rows);summarize(rows,directory(tag))
        return
    if k=='adapt':adapt(tag,size,c['modes']);return
    if k=='scale':
        winner=best2();event(tag,'по D=12 выбрана '+winner)
        adapt(tag,'2b',['A0',winner],seeds=(44,55))
        adapt('2b_all','2b',['all'],allheads=True)
        merged=[]
        for key in ('2b_main',tag):
            p=directory(key)/'pairs.csv'
            if not p.exists():continue
            for z in csv.DictReader(p.open()):
                if z['method']==winner:merged.append({**z,'gate':z['gate']=='True','delta_pp':float(z['delta_pp'])})
        if merged:table(directory(tag)/'five_seeds.csv',merged);summarize(merged,directory(tag))
        return
    if k=='pretrained':
        single(big(tag,size,'frozen'))
        if size=='17b':single(big(tag,size,'few'))
        v=single(big(tag,size,'base'))
        if v:
            single(big(tag,size,'sweep',parent=basepath(size),heads=select(size)))
            if size=='4b':
                projection=read(basepath(size)/'speed.json')['projected']
                seeds=SEEDS if projection*2.5<=8*3600 else (11,)
                event(tag,f'прогноз из первых 50 шагов {projection/3600:.2f} ч на базу, seed {seeds}')
                adapt(tag,size,['A0',best2()],seeds=seeds)
        return
    if k=='morebases':
        for s in (22,33):single(big(tag,size,'base',seed=s))
        return
    if k=='ladder':
        t=c['task'];p=directory(t)/'V0_fit_11'/'done.json'
        if read(p,{}).get('passed'):return
        for level in (1,2,3):
            if time.time()>read('ladder22.json')['end']:raise RuntimeError('истекло время резервных проверок')
            key=tag+'_'+str(level)
            controls(dict(label=key,task=t,methods=['V0'],seeds=[11],level=level))
            if read(directory(key)/'V0_fit_11'/'done.json',{}).get('passed'):
                methods=next(x['methods'] for x in PLAN if x['label']==t)
                put(Path('journal')/(tag+'_deferred.json'),dict(label=tag+'_compare',task=t,methods=methods,level=level,kind='models'))
                return
        return
    raise KeyError(k)
def campaign():
    global pool,background
    background=[];pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    plan()
    for c in PLAN:
        tag=c['label']
        if c['kind']=='ladder' and not Path('ladder22.json').exists():put('ladder22.json',dict(end=time.time()+43200))
        target=J/(tag+'.json')
        if read(target,{}).get('status')=='complete':continue
        put(target,dict(status='running'));plan()
        event(tag,'старт группы')
        try:
            run_group(c)
            if tag=='2b_controls':paired_controls()
            state='partial' if list(directory(tag).glob('*/failed.json')) else 'complete'
            put(target,dict(status=state,end=now()))
        except Exception as exc:
            append(J/'errors.log',traceback.format_exc())
            event(tag,'проблема группы '+str(exc)[:150]);put(target,dict(status='partial',end=now()))
        plan()
    for path in sorted(J.glob('ladder_*_deferred.json')):
        run_group(read(path))
    for u in background:u.result()
    pool.shutdown()
    plan();status('конец очереди','см. PLAN.csv и journal/events.md')
    put('finished.json',dict(at=now(),failures=len(list(ROOT.glob('*/*/failed.json'))),remaining=remaining()))
