from common18 import *
import subprocess,sys,signal,concurrent.futures,datetime,threading,traceback
J=Path('journal');J.mkdir(exist_ok=True)
CLOCK=Path('clock.json')
LOCK=threading.RLock()
if not CLOCK.exists():put(CLOCK,dict(start=time.time(),hours=100))
def remaining():
    c=read(CLOCK)
    return c['start']+c['hours']*3600-time.time()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def event(what,reason):
    with LOCK:append(J/'events.md',f'- {now()} · {what} · {reason}')
def status(step,nxt):
    lines=['# Binomial Attention · очередь 22 декабря','',f'Обновлено {now()}  ',f'Этап {step}  ',f'Далее — {nxt}  ',f'Осталось в текущем окне {max(0.,remaining()/3600):.2f} ч','',
        'Только train, val-ID и val-OOD. Закрытый test отключён. Отклонения и пропуски в journal/events.md.','',
        '| Запуск | Состояние | Результат или причина |','|---|---|---|']
    for p in sorted(ROOT.glob('*/*/spec.json')):
        d=p.parent
        obj=read(d/'done.json') or read(d/'failed.json') or read(d/'progress.json') or {}
        state='готов' if (d/'done.json').exists() else 'пропущен' if (d/'failed.json').exists() else 'в очереди или выполняется'
        info=', '.join(f'{k}={round(v,5) if isinstance(v,float) else str(v)[:90]}' for k,v in obj.items() if k in ('passed','accuracy_D16_D32','noise','val_id','val_ood','sbar','tag','n','step','loss','seconds','reason','winner','capacity','depth','best','candidates','rate','outcome','acc','gap'))
        lines.append(f'| {d.parent.name}/{d.name} | {state} | {info} |')
    if (J/'events.md').exists():lines+=['','## Журнал','']+(J/'events.md').read_text().splitlines()[-60:]
    f=Path('STATUS.new');f.write_text('\n'.join(lines)+'\n');f.replace('STATUS.md')
def stop(proc):
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(20)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()
def run(spec):
    step,name=spec['step'],spec['name'];d=directory(step)/name;d.mkdir(exist_ok=True)
    file=d/'spec.json'
    if file.exists():assert read(file)==spec,(spec,read(file))
    else:put(file,spec)
    if (d/'done.json').exists():return read(d/'done.json')
    if (d/'failed.json').exists():return None
    if remaining()<=0:return None
    ladder_end=read('ladder.json',{}).get('end',1e30) if step==8 else 1e30
    if time.time()>=ladder_end:
        event(name,'лимит этапа 8, отложено');return None
    prev=read(d/'attempts.json',[])
    while len([v for v in prev if v['result'] not in ('window','ladder_limit')])<2:
        if remaining()<=0:return None
        index=len(prev)+1
        config=spec.copy()
        if index>1 and 'bs' in spec:config['bs']=max(1,spec['bs']//2)
        env=dict(os.environ,JOB_DIR=str(d),JOB_SPEC=json.dumps(config),JOB_ATTEMPT=str(index))
        log=d/f'attempt_{index}.log'
        event(name,f"попытка {index}, лимит {spec['estimate']*3} с")
        start=time.monotonic()
        with log.open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',spec['script']],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            reason=None
            try:
                while p.poll() is None:
                    if time.time()>=ladder_end:
                        reason='ladder_limit';stop(p);break
                    if remaining()<=0 or time.monotonic()-start>3*spec['estimate']:
                        reason='window' if remaining()<=0 else 'timeout';stop(p);break
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
            finally:
                if p.poll() is None:stop(p)
        if not reason:reason='ok' if p.returncode==0 and (d/'done.json').exists() else 'exit '+str(p.returncode)
        prev.append(dict(at=now(),result=reason,elapsed=time.monotonic()-start,log=log.name));put(d/'attempts.json',prev)
        event(name,reason)
        if reason=='ok':return read(d/'done.json')
        if reason in ('window','ladder_limit'):return None
    put(d/'failed.json',dict(reason='две неудачные попытки, см. attempts.json и журналы'))
    event(name,'пропуск после второй ошибки');return None
def batch(specs,width=1):
    if not specs:return []
    for cfg in specs:
        p=directory(cfg['step'])/cfg['name']/'spec.json'
        if not p.exists():put(p,cfg)
    status(specs[0]['step'],specs[0]['name'])
    outs=[]
    for i in range(0,len(specs),width):
        if remaining()<=0:break
        with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
            outs.extend(pool.map(run,specs[i:i+width]))
        status(specs[0]['step'],specs[min(len(specs)-1,i+width)]['name'])
    if remaining()<=0:
        status(specs[0]['step'],'окно закончилось, остаток очереди сохранён в плане и spec.json');raise SystemExit(0)
    return outs
