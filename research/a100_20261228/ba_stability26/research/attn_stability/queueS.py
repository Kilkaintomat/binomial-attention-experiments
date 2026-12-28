"""A serial successor. No writes in either earlier campaign."""
from baseS import *
import subprocess,fcntl,traceback,shutil
def status(message):
    info=dict(at=now(),message=message)
    put(HERE/'STATUS.json',info)
    lines=['# Устойчивость внимания',now(),message]
    for f in sorted(OUT.glob('*/spec.json')):
        p=f.parent
        label='готово'if (p/'done.json').exists()else 'ошибка'if (p/'failed.json').exists()else 'в работе'
        lines.append('- '+p.name+' · '+label+' '+str(read(p/'progress.json',{}))[:160])
    write(HERE/'STATUS.md','\n\n'.join(lines)+'\n')
def ready():
    return read(PREVIOUS/'STATUS.json',{}).get('status') in ('finished','finished with errors') and (ROUTES/'results/final.json').is_file()
def wait_before_start():
    status('В конце очереди. Ждём завершения 1 → 4 → 2 → 3 и всех доступных этапов серии правых связей.')
    log('waiting for both predecessors')
    while True:
        if ready():
            try:fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:
                gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True)
                name=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True)
                if ready() and gpu.returncode==0 and not gpu.stdout.strip() and 'A100' in name.stdout:return
                fcntl.flock(8,fcntl.LOCK_UN)
        time.sleep(60)

def inventory():
    models=[];inv=[]
    def record(label,family,s,source,w,T,reason):
        ok=w.is_file()
        inv.append(dict(model=label,family=family,seed=s,checkpoint=source,found=ok,T=T,decision=reason if ok else 'отсутствует'))
        if ok and T and reason=='измерить':models.append(dict(label=label,family=family,seed=s,T=T,weight=str(w.resolve())))
    for s in SEEDS:
        for task,fam in [('A-F4','maze'),('B-vt4','vt')]:
            key=f'L-{task}-s{s}'
            record(key,fam,s,key,Path('pilot/runs')/key/'model.pt',0,'один проход с полиномом в последнем слое, общих итераций нет')
        tag=f'2_time_L_{s}';p=PREVIOUS/'results'/tag
        record('maze26_'+str(s),'text',s,tag,p/'model.pt',2,'измерить' if read(p/'done.json') else 'нет завершённого задания')
        key=f'20261226_4_fit_masked_L_{s}';p=ROUTES/'results'/key
        record('mazeL_'+str(s),'text',s,key,p/'model.pt',int(read(p/'spec.json',{}).get('loops',1)),'измерить' if read(p/'done.json') else 'нет завершённого задания')
        key=f'20261226_3_masked_L_{s}';p=ROUTES/'results'/key
        record('vtL_'+str(s),'vt',s,key,p/'resume.pt',4,'измерить' if read(p/'done.json') else 'нет завершённого задания')
        g=OUT/f'graph_train_{s}'
        record('graphL_'+str(s),'graph',s,'graph_train_'+str(s),g/'model.pt',12,'измерить'if read(g/'done.json')else 'нет завершённого задания')
    for f,key,source in [('qwen35','2b_base_11',Path('follow/results/20261218_2/2b_base_11')),('qwen17','C_train',Path('results/20261222_C_train'))]:
        record(f,f,11,key,source/'adapter.pt',0,'контроль соседних слоёв')
    inv.append(dict(model='vt_L · smoke',family='vt',seed=11,checkpoint='vt_L',found=True,T=0,decision='техническая проверка в один шаг, без маски правого маршрута'))
    inv.append(dict(model='Ouro-1.4B',family='optional',seed='',checkpoint='—',found=False,T=0,decision='пропуск, готовых локальных весов нет в исходном окружении'))
    table(OUT/'inventory.csv',inv)
    return models

def job(key,**spec):
    d=OUT/key;d.mkdir(exist_ok=True,parents=True)
    spec=json.loads(json.dumps(spec))
    assert read(d/'spec.json',spec)==spec
    put(d/'spec.json',spec)
    if read(d/'done.json'):return True
    if read(d/'failed.json'):return False
    for attempt in (1,2):
        exitfile=d/f'exit{attempt}.json'
        if exitfile.exists():continue
        status('Выполняется '+key);log(f'{key} start {attempt}')
        with (d/f'attempt{attempt}.log').open('a')as f:
            p=subprocess.Popen([sys.executable,'-Bu',str(HERE/'measureS.py'),str(d)],env=dict(os.environ,TRY=str(attempt)),
                    pass_fds=(8,9),stdout=f,stderr=subprocess.STDOUT)
            while p.poll()is None:
                try:p.wait(60)
                except subprocess.TimeoutExpired:status('Выполняется '+key)
        put(exitfile,dict(code=p.returncode,at=now()))
        if p.returncode==0 and read(d/'done.json'):
            log(key+' done');return True
        log(key+' failed '+str(p.returncode))
    put(d/'failed.json',dict(at=now(),reason='две попытки завершились ошибкой'))
    return False
def campaign():
    put(OUT/'started.json',dict(at=now()))
    initial=inventory()
    # The task asks for training only when Maze 8x8 has no tied checkpoint.
    if not any(z['family'] in ('graph','text') for z in initial) or any((OUT/f'graph_train_{s}'/'spec.json').is_file()for s in SEEDS):
        for s in SEEDS:job(f'graph_train_{s}',kind='train',family='graph',seed=s,steps=24000)
    models=inventory()
    for family in ['qwen35','qwen17']:job(family,kind='qwen',family=family,seed=11)
    for m in sorted(models,key=lambda v:v['family']=='text'):
        for task in (['d4','d8']if m['family']=='vt'else ['maze8','maze12']):
            key=m['label']+'_'+task
            job(key,kind='loop',task=task,depth=int(task[1:])if task.startswith('d')else None,**m)
    from chartsS import report
    report(OUT,HERE)
    failed=[f.parent.name for f in OUT.glob('*/failed.json')]
    put(OUT/'final.json',dict(at=now(),failed=failed))
    status('Завершено. Пропуски отражены в отчёте.' if failed else 'Завершено, отчёт сформирован.')
if __name__=='__main__':
    os.fstat(9);os.fstat(8)
    if read(OUT/'final.json'):sys.exit(0)
    OUT.mkdir(exist_ok=True,parents=True)
    try:
        wait_before_start();log('GPU lock acquired after both predecessors');campaign()
    except Exception:
        log(traceback.format_exc());status('Ошибка диспетчера. См. events.log.');raise
