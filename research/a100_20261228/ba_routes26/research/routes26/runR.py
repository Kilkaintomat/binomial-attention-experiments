"""Sequential continuation of the four-job campaign. All writes stay in the new worktree."""
from baseR import *
import subprocess,signal,traceback,fcntl
from collections import defaultdict
LIMIT_HOURS=33
def atomic(p,text):
    t=p.with_suffix('.partial');t.write_text(text);t.replace(p)
def log(text):
    line=now()+' '+text;append(HOME/'events.log',line);print(line,flush=True)
def note(text):
    if text not in (HOME/'DEVIATIONS.md').read_text():append(HOME/'DEVIATIONS.md','\n- '+now()+' '+text)
def skip(key,text):
    put(RUN/'skipped'/(key+'.json'),dict(reason=text))
    log(key+' '+text)
def status(msg,job=None):
    state=dict(at=now(),message=msg,active=job)
    put(HOME/'STATUS.json',state)
    lines=['# Binomial Attention · продолжение', '',now()+' · '+msg,'','Следующий этап или текущая задача — '+(job or msg),'']
    for p in sorted((RUN/'steps').glob('*.json')):
        lines.append('- '+p.stem+' · '+read(p)['summary'])
    lines.extend(['','| Задание | Состояние | Результат |','|---|---|---|'])
    for p in sorted(RUN.glob('20261226_*/spec.json')):
        dest=p.parent;z=read(dest/'done.json');err=read(dest/'failed.json')
        info=z or err or read(dest/'progress.json',{})
        data=[f'{k}={round(v,5) if isinstance(v,float) else v}'for k,v in info.items() if k not in ('at','stream','init','tau','source')]
        lines.append('| '+dest.name+' | '+('готово' if z else 'сбой' if err else 'в работе')+' | '+', '.join(data)[:190]+' |')
    for p in sorted((RUN/'skipped').glob('*.json')):lines.append('| '+p.stem+' | пропуск | '+read(p)['reason']+' |')
    atomic(HOME/'STATUS.md','\n'.join(lines)+'\n')
def mark(key,text):
    put(RUN/'steps'/(key+'.json'),dict(summary=text,at=now()));log(key+' '+text);status(text)
def job(key,script,estimate,**opts):
    dest=path(key);dest.mkdir(exist_ok=True,parents=True)
    spec=dict(key=key,script=script,estimate=estimate,**opts)
    checkhash(dest/'spec.json',spec)
    if read(dest/'done.json'):return read(dest/'done.json')
    if read(dest/'failed.json'):return None
    for attempt in [1,2]:
        end=dest/f'exit{attempt}.json'
        if end.exists():continue
        if time.time()>=DEADLINE:raise TimeoutError('Лимит серии исчерпан')
        log(f'{key} start {attempt}');status('Идёт расчёт',key)
        began=time.time();limit=min(DEADLINE,began+3*estimate)
        with (dest/f'attempt{attempt}.log').open('a')as f:
            p=subprocess.Popen([sys.executable,'-Bu',str(HOME/script),str(dest)],env=dict(os.environ,TRY=str(attempt)),
                    stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(8,9))
            try:
                while p.poll() is None and time.time()<limit:
                    try:p.wait(max(0.,min(60.,limit-time.time())))
                    except subprocess.TimeoutExpired:status('Идёт расчёт',key)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        put(end,dict(seconds=time.time()-began,code=p.returncode))
        if p.returncode==0 and read(dest/'done.json'):
            log(key+' done');status('Задание завершено',key);return read(dest/'done.json')
        if time.time()>=DEADLINE:
            skip(key,'Остановка по времени на последней контрольной точке')
            raise TimeoutError('Лимит серии исчерпан')
        note(f'{key}, попытка {attempt}, код {p.returncode}. '+('Повтор с контрольной точки.' if attempt==1 else 'Пропуск после повтора.'))
    put(dest/'failed.json',dict(reason='две неудачные попытки'))
    skip(key,'Две неудачные попытки, журналы сохранены');return None
def success(key):return read(path(key)/'done.json')
def big(key,kind,seed,estimate,**kw):return job(key,'bigR.py',estimate,seed=seed,kind=kind,**kw)
def stage1():
    sums=defaultdict(list)
    for s in SEEDS:
        key=f'1_map_{s}'
        if big(key,'map',s,720):
            for row in rows(path(key)/'heads.csv'):
                if row['order']=='direct' and row['split']=='train' and row['edge']=='R_c':
                    sums[int(row['layer']),int(row['head'])].append(float(row['hit']))
    allok=len(sums)==48 and all(len(v)==24 for v in sums.values())
    if not allok:note('Неполная карта голов. Используем заранее заданную контрольную пару, подбор по неполной карте исключён.')
    rank=sorted(((-st.mean(v),k)for k,v in sums.items()))
    if rank:table(RUN/'ranking.csv',[dict(layer=i,head=h,rc=-v,n=len(sums[i,h]))for v,(i,h)in rank])
    best=[list(k)for _,k in rank[:2]] if allok else FIXED
    score=-rank[0][0] if allok else 0.
    frozen('heads',dict(selected=best,supervise=best if score>=.1 else FIXED,hit=score,complete=allok))
    mark('1.1',f'Лучшая пара {best}, среднее попадание R-c на прямых обучающих графах {score:.2%}. Далее D12.')
    key='1_choose'
    z=big(key,'choose',11,1300,heads=best)
    if z:
        grid=[v for v in rows(path(key)/'metrics.csv')if v['order']=='direct' and int(v['r'])>=66]
        picked=max(grid,key=lambda v:(float(v['acc']),-int(v['r']),v['subset']=='one',v['operator']=='raw',-float(v['alpha'])))
        choice=[picked['subset'],picked['operator'],int(picked['r']),float(picked['alpha'])]
    else:
        choice=['pair','raw',96,1.]
        note('Подбор на D12 не завершился. Диагностический резерв для сетки контролей — пара, raw, r=96, α=1.')
    frozen('selection',dict(best=choice,valid=bool(z and allok)))
    mark('1.2',f'На D12 заморожено {choice}. Далее парные контроли.')
    count=0
    for s in SEEDS:
        if big(f'1_controls_{s}','controls',s,1500,heads=best,best=choice,extra_one=score>=.9 and choice[0]!='one'):count+=1
    mark('1.3',f'Контроли D16 и D32, завершено {count}/3. Далее обязательное обучение связей.')
    return bool(allok and z and count==3)

def stage2():
    chosen=read(RUN/'heads.json',{})
    pair=chosen.get('supervise',FIXED)
    scores={}
    for lam in (.1,1.):
        z=big('2_pilot_'+str(lam),'fit',11,1800,heads=pair,arm='pilot',steps=150,lam=lam)
        if z:scores[lam]=z['hit']
    if len(scores)<2:note('Подбор λ неполный, используем резерв λ=1.')
    lam=max(scores,key=scores.get) if len(scores)==2 else 1.
    frozen('lambda',dict(lam=lam,hits=scores))
    mark('2.0',f'Пилоты R-c {scores}, λ={lam}, головы {pair}. Далее E0, E1, E2.')
    trained={};arms=['E0','E1','E2']
    for arm in arms:
        for s in SEEDS:
            z=big(f'2_fit_{arm}_{s}','fit',s,11500,arm=arm,heads=pair,steps=1000,lam=0. if arm=='E0' else lam)
            if z:trained[arm,s]=z
        if arm=='E2':
            if any(trained.get((arm,s),{}).get('alpha',1.)<.3 for s in SEEDS):arms.append('E2-fix')
            else:skip('2_E2-fix','Среди завершённых E2 нет α ниже 0,3')
        mark('2.1_'+arm,f'{arm}, готовы {sum((arm,s)in trained for s in SEEDS)}/3. Проверка начальных весов и примеров по seed.')
    paired=all(len({(v['init'],v['stream'])for (a,t),v in trained.items() if t==s})==1 for s in SEEDS)
    if not paired:note('Проверка пар E не пройдена. Общий вывод о выигрыше исключён.')
    frozen('matching',dict(paired=paired,arms=arms))
    count=0
    for arm in arms:
        used=96
        if arm!='E0':
            available=[]
            for s in SEEDS:
                if (arm,s)not in trained:continue
                key=f'2_select_{arm}_{s}'
                if big(key,'e_select',s,480,arm=arm,heads=pair,source=f'2_fit_{arm}_{s}',gain=trained[arm,s]['alpha']):
                    available.append({int(v['r']):float(v['acc'])for v in rows(path(key)/'metrics.csv')if v['order']=='direct'})
            if len(available)==3:used=max([96,128],key=lambda r:st.mean([a[r]for a in available]))
            else:note(f'{arm}, D12 не завершена для всех seed. Диагностический r=96.')
            frozen('choice_'+arm,dict(r=used,count=len(available)))
        for s in SEEDS:
            if (arm,s) not in trained:
                skip(f'2_eval_{arm}_{s}','Нет дообученного адаптера');continue
            if big(f'2_eval_{arm}_{s}','e_eval',s,2300,arm=arm,heads=pair,source=f'2_fit_{arm}_{s}',r=used,gain=trained[arm,s]['alpha']):count+=1
        mark('2.2_'+arm,f'{arm}, оценка всех глубин, выбранное r={used if arm!="E0" else "без переноса"}. Всего оценено {count} адаптеров.')
    return paired and count==len(arms)*3 and len(scores)==2

def stage3():
    ar=[]
    for n in (4,8):
        for v in (4,16):
            for method in ('two','full'):
                for s in SEEDS:
                    z=job(f'3_ar_{n}_{v}_{method}_{s}','smallR.py',520,kind='ar',method=method,seed=s,n=n,values=v,steps=20000)
                    if z:ar.append(z['minimum'])
    arpass=len(ar)==24 and min(ar)>=.95
    if not arpass:
        audit=job('3_audit','smallR.py',400,kind='audit')
        note('Ассоциативная задача не прошла все пороги. Проверены загрузка, позиции, смена вопроса, маска и функция потерь. Результат аудита — '+('проверки пройдены, причина не установлена.' if audit else 'есть ошибка, см. журнал.'))
    mark('3.1',f'Вспоминание, минимум {min(ar,default=0):.2%}, порог пройден — {arpass}. Далее D0/D1.')
    short=[]
    for dep in (0,1):
        for nm in ('fixed','random'):
            for nq in (1,4):
                for s in SEEDS:
                    key=f'3_short_{dep}_{nm}_{nq}_{s}'
                    z=job(key,'smallR.py',220,kind='short',seed=s,method='V0',names=nm,depth=dep,questions=nq,steps=4000)
                    if z and nm=='random':short.append(z['minimum'])
    mark('3.2',f'На новых графах минимум {min(short,default=0):.2%}, порог пройден — {len(short)==12 and min(short)>=.95}. Далее независимая диагностика с маской.')
    for method in ('V0','B-lin','L'):
        for s in SEEDS:job(f'3_masked_{method}_{s}','smallR.py',1700,kind='masked',method=method,seed=s,steps=12000)
        curve=defaultdict(list)
        for s in SEEDS:
            key=f'3_masked_{method}_{s}'
            if success(key):
                for v in rows(path(key)/'metrics.csv'):
                    if v['order']=='direct' and int(v['depth'])==12:curve[v['r'],v['loops']].append(float(v['acc']))
        if not curve:
            skip('3_val_'+method,'Отсутствует D12.');continue
        choice=max(curve,key=lambda k:st.mean(curve[k]))
        frozen('mask_'+method,list(choice))
        for s in SEEDS:
            k=f'3_masked_{method}_{s}'
            if success(k):job(f'3_val_{method}_{s}','smallR.py',550,kind='masked',method=method,seed=s,steps=12000,fresh=True,source=k)
    mark('3.3','Прямой и перемешанный порядок сохранены раздельно. Маска раскрывает граф. Далее Maze.')

def stage4():
    for mask in ('masked','free'):
        for method in ('V0','B-lin'):
            for s in SEEDS:
                job(f'4_reuse_{mask}_{method}_{s}','mazeR.py',500,kind='legacy',method=method,mask=mask,seed=s)
    mark('4.1','Проверены доступные старые веса. Далее измерение времени и новая валидация.')
    if not job('4_audit','mazeR.py',400,kind='audit'):
        skip('4_fit','Не пройдена независимая проверка графов.');return
    timing=job('4_speed','mazeR.py',920,kind='speed')
    if not timing:skip('4_loop','Нет калибровки времени, сравнение L пропущено.')
    def train(method,mask,seed):
        return job(f'4_fit_{mask}_{method}_{seed}','mazeR.py',1950,kind='train',steps=12000,seed=seed,
                   method=method,mask=mask,loops=timing['loops'] if timing and method=='L' else 1)
    base=[train('V0','masked',s)for s in SEEDS]
    vals=[z['le4']for z in base if z and z['le4'] is not None]
    passed=len(vals)==3 and st.mean(vals)>=.90
    if not passed:
        diag=job('4_debug','mazeR.py',410,kind='audit')
        note('V0 на путях до четырёх рёбер не прошла порог. Повторно проверены исходные логиты, маски смежности, переименование и метки. Дальнейшие сравнения имеют диагностический статус.')
        if not diag:skip('4_main','Проверка чтения графа не прошла.');return
    frozen('maze_gate',dict(short4=vals,passed=passed))
    mark('4.2a',f'Точность V0 на путях ≤4 по seed {vals}, порог пройден — {passed}. Далее сравнение бюджетов.')
    for method in ['V0+','B-lin']+(['L']if timing else []):
        for s in SEEDS:train(method,'masked',s)
    for mask in ('random','free'):
        for method in ('V0','B-lin'):train(method,mask,11)
    mark('4.2b','Maze, серии со случайной маской и без маски служат контролем одного seed. Далее проверка условий B-kron.')

def stage5():
    if not job('5_cpu','checkR.py',150,kind='kron'):
        skip('5_gpu','Не выполнены проверки B-kron на CPU.');return
    for causal in (True,False):
        for s in SEEDS:
            key=f'5_fit_{int(causal)}_{s}'
            z=big(key,'fit',s,3600,heads=FIXED,arm='K',steps=300,causal=causal)
            if z:big(f'5_eval_{int(causal)}_{s}','k_eval',s,800,heads=FIXED,source=key,causal=causal)
    mark('5','Левый маршрут, два режима причинности. Все измерения с известным графом.')


def report(final):
    import summaryR
    try:summaryR.write_report(final)
    except Exception:
        append(HOME/'analysis_errors.log',traceback.format_exc());log('Ошибка формирования сводки, см. analysis_errors.log')
        if final:raise
def campaign():
    global DEADLINE
    clock=read(RUN/'clock.json')
    if not clock:
        clock=dict(start=now(),end=time.time()+3600*LIMIT_HOURS if LIMIT_HOURS else None)
        put(RUN/'clock.json',clock)
    DEADLINE=clock['end'] or float('inf')
    status('В работе','1.1')
    passed={};jobs=[stage1,stage2,stage3,stage4,stage5]
    for i,func in enumerate(jobs,1):
        try:
            if time.time()>=DEADLINE:raise TimeoutError
            if i==5 and not all(passed.get(k) for k in (1,2)):
                skip('5','Для B-kron требуются завершённые этапы 1 и 2.');continue
            passed[i]=func()
        except TimeoutError:
            for k in range(i,6):skip('budget_'+str(k),'Время серии исчерпано. Сохранены завершённые задания.')
            break
        except Exception as e:
            append(HOME/'errors.log',traceback.format_exc())
            skip('stage_'+str(i),'Сбой диспетчера этапа '+str(i)+' · '+repr(e)[:165]);note(f'Этап {i}, ошибка анализа, переход к следующему доступному шагу.')
        report(False)
    report(True)
    put(RUN/'final.json',dict(at=now(),stages=passed,expired=time.time()>=DEADLINE))
    status('Завершено. Ограничения и пропуски приведены в отчёте.')
def previous_ready():
    info=read(PREVIOUS/'STATUS.json',{})
    return info.get('status') in ('finished','finished with errors') and not info.get('active')
def wait_for_gpu():
    status('Ожидает полного завершения предыдущей очереди 1 → 4 → 2 → 3','1.1 · карта 48 голов')
    log('waiting for previous supervisor and GPU lock')
    while True:
        if previous_ready():
            # Use the same inode and type of advisory lock as the predecessor.
            try:fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:
                gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True)
                name=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True)
                if previous_ready() and gpu.returncode==0 and not gpu.stdout.strip() and 'A100' in name.stdout:
                    log('previous campaign finished; exclusive GPU lock acquired')
                    return
                fcntl.flock(8,fcntl.LOCK_UN)
        time.sleep(45)
if __name__=='__main__':
    os.fstat(9);os.fstat(8);RUN.mkdir(exist_ok=True,parents=True)
    if read(RUN/'final.json'):sys.exit(0)
    wait_for_gpu()
    try:campaign()
    except Exception:
        append(HOME/'errors.log',traceback.format_exc())
        status('Сбой диспетчера. Журнал в errors.log.');raise
