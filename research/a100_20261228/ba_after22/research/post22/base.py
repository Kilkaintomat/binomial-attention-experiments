from pathlib import Path
import sys,os,datetime,subprocess,random,json,math,csv,time,signal,hashlib,statistics,itertools
sys.path.insert(0,str(Path('prior').resolve()))
from common18 import read,put,save,table,append,digest
ROOT=Path('results')
def folder(s):
    p=ROOT/('20261222_'+s);p.mkdir(parents=True,exist_ok=True);return p
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(timespec='seconds')
def log(msg):append('events.log',now()+' '+msg)
def done(s):return read(folder(s)/'done.json',{})
def stopat():return read('clock.json')['end']
def finish(p,**kw):put(p/'done.json',dict(at=now(),**kw))
def status():
    import fcntl
    with open('status.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        stages=sorted(ROOT.glob('20261222_*'),key=lambda p:p.stat().st_mtime)
        lines=['# Серия A–G, валидация',now()+' МСК',f"Остаток окна {max(0,(stopat()-time.time())/3600):.2f} ч",'','Следуем A4 → A1–A3 → A5 → C → D → E → F1 → F2 → G. B выполняется параллельно с A. Условия и причины переходов записаны ниже.','']
        for d in stages:
            state='готово' if (d/'done.json').exists() else 'ошибка' if (d/'failed.json').exists() else 'идёт или приостановлено'
            z=read(d/'done.json') or read(d/'progress.json') or {}
            lines.append('* '+d.name+' — '+state+' '+str(z)[:280])
        if Path('events.log').exists():lines+=['','## Переходы и решения','']+['* '+v for v in Path('events.log').read_text().splitlines()[-80:]]
        Path('STATUS.tmp').write_text('\n'.join(lines)+'\n');Path('STATUS.tmp').replace('STATUS.md')
def run(name,file,estimate,limit=None,**cfg):
    d=folder(name)
    if done(name):return done(name)
    if (d/'failed.json').exists():return {}
    spec=dict(name=name,file=file,estimate=estimate,**cfg)
    if (d/'spec.json').exists():assert read(d/'spec.json')==spec
    put(d/'spec.json',spec)
    end=min(stopat(),limit or stopat())
    for attempt in (1,2):
        if time.time()>=stopat():raise SystemExit
        if time.time()>=end:break
        if (d/f'end{attempt}.json').exists():continue
        start=time.time();deadline=min(start+estimate*3,end)
        log(f'{name} · запуск {attempt} · лимит {round(deadline-start)} с');status()
        with open(d/f'attempt{attempt}.log','a') as f:
            proc=subprocess.Popen([sys.executable,'-Bu',file,str(d)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,TRY=str(attempt)))
            try:
                while proc.poll() is None and time.time()<deadline:
                    try:proc.wait(timeout=min(15,max(0,deadline-time.time())))
                    except subprocess.TimeoutExpired:status()
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(15)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        put(d/f'end{attempt}.json',dict(code=proc.returncode,seconds=time.time()-start))
        if done(name):
            log(name+' · завершено');status();return done(name)
        log(name+' · прервано, код '+str(proc.returncode))
    if time.time()>=stopat():raise SystemExit
    put(d/'failed.json',dict(at=now(),reason='limit' if time.time()>=end else 'failed twice'));status()
    return {}
def args():
    d=Path(sys.argv[1]);return d,read(d/'spec.json')
