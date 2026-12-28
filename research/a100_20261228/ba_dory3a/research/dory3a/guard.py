"""Synchronous prelude to 04_fractions. Never touch an existing experiment process."""
import fcntl, json, os, subprocess, sys, time, traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]
OUT=D/'results'
H=Path(os.environ['LINKS'])/'results'
STATE=H/'03a_dory.json'
BUDGET=21600

def stamp():
    return datetime.now(timezone(timedelta(hours=3))).isoformat(timespec='seconds')

def put(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    os.replace(tmp,path)

def verified():
    assert (H/'03_links.done').is_file() and (H/'SHORT_1_3_RU.md').stat().st_size>0
    assert not (H/'04_fractions.done').exists()
    for path in ('code.sha256','assets.sha256','data/prepared.sha256'):
        subprocess.run(['sha256sum','-c','--quiet',path],cwd=D,check=True)
    subprocess.run(['sha256sum','-c','--quiet','checksums'],cwd=D/'model',check=True)
    assert (D/'model/.ready').exists()

def run():
    os.chdir(D)
    OUT.mkdir(exist_ok=True)
    terminal=H/'03a_dory.terminal.json'
    if terminal.is_file():return
    os.fstat(8);os.fstat(9)
    with (D/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if terminal.is_file():return
        status='failed'
        startfile=OUT/'first_start.json'
        if not startfile.exists():put(startfile,dict(ts=time.time(),at=stamp()))
        since=json.loads(startfile.read_text())
        deadline=since['ts']+BUDGET
        env={**os.environ,'DORY_END':str(deadline-50),'PYTHONPATH':str(HERE),
             'TRITON_CACHE_DIR':str(D/'runtime/triton'),'OPENBLAS_NUM_THREADS':'1',
             'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
        common=dict(stage='03a_dory',after='03_links',before='04_fractions',start=since['at'],budget_s=BUDGET)
        with (D/'logs/worker.log').open('a') as log:
            try:
                put(STATE,dict(**common,status='checking'))
                verified()
                if time.time()>deadline-80:status='budget'
                else:
                    put(STATE,dict(**common,status='running',at=stamp()))
                    cmd=[sys.executable,'-Bu',str(HERE/'evaluate.py')]
                    # timeout applies only to our Dory subprocess, never to the dispatcher/parent.
                    r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(8,9),
                                     timeout=max(1,deadline-time.time()-25))
                    status='failed' if r.returncode else json.loads((OUT/'worker_status.json').read_text())['status']
            except subprocess.TimeoutExpired:status='budget'
            except Exception:
                traceback.print_exc(file=log)
            try:
                if status=='failed' and any((OUT/'paired').glob('*.npz')):status='partial_error'
                subprocess.run([sys.executable,'-Bu',str(HERE/'summarize.py'),status],
                    env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
            except Exception:
                traceback.print_exc(file=log)
                status='report_error'
                (OUT/'REPORT_DORY_TRANSPORT_RU.md').write_text('# Dory2.0 · Ошибка сводки\n\nДанные оставлены для повторного расчёта. См. logs/worker.log.\n')
            finally:
                opt=OUT/'stage17.json'
                rule=json.loads(opt.read_text()) if opt.is_file() else {}
                put(H/'17_dory.json',dict(model='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16',
                    include_17_0=True,eligible_17_2_17_3=bool(rule.get('eligible_17_2_17_3',False)),
                    source='03a_dory',status=status))
                report=H/'REPORT_DORY_TRANSPORT_RU.md'
                report.write_bytes((OUT/report.name).read_bytes())
                state=dict(**common,status=status,at=stamp(),elapsed_s=round(time.time()-since['ts'],1))
                if status=='complete':put(H/'03a_dory.done',state)
                put(STATE,state);put(terminal,state)
                print('Dory 3a terminal',state,flush=True)
if __name__=='__main__':run()
