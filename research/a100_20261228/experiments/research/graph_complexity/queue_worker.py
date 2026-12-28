"""An exclusive local queue for the allocated Jupyter GPU."""
import argparse
import datetime
import errno
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'vt_depth_20261214'
sys.path.insert(0,str(HERE.parent/'language_transport_20261105'/'code'))
from common import atomic,read,freeze,append,digest
TASKS=['drar','vt_dag','simplelogic','qa5','clutrr','metaqa']
def make_plan():
    jobs=[]
    def add(task,method,phase,seed,steps,needs=(),layers=4,r=None):
        j=dict(task=task,method=method,phase=phase,seed=seed,steps=steps,layers=layers,
               r=r or (8 if method=='binomial' else 1),batch=8 if phase=='smoke' else 32,
               lr=.002 if phase=='smoke' else .001,requires=list(needs))
        j['id']=f'{phase}_{task}_{method}_s{seed}'
        jobs.append(j)
        return j['id']
    methods=['baseline','binomial']; prereqs={}
    for task in ['repro']+TASKS:
        sm=[add(task,m,'smoke',901,100) for m in methods]
        pi=[add(task,m,'pilot',901,100,sm) for m in methods]
        prereqs[task]=pi
        if task!='repro':
            a=add(task,'baseline','main',11,8000,pi)
            add(task,'binomial','main',11,8000,[*pi,a])
    for seed in [22,33]:
        for task in TASKS[:3]:
            a=add(task,'baseline','main',seed,8000,prereqs[task])
            add(task,'binomial','main',seed,8000,[*prereqs[task],a])
    for task in TASKS[:2]:
        add(task,'baseline','deep6',11,8000,prereqs[task],layers=6)
        add(task,'binomial','order4',11,8000,prereqs[task],r=4)
    freeze(HERE/'manifest.json',dict(version=1,jobs=jobs,
           primary_endpoint='free exact match at 8000 updates; paired by input id',
           compute='nearest timed binomial checkpoint to final baseline train seconds, gap reported',
           priority='first pair each task, then seeds 22/33 on primary mechanistic tasks, then controls'))
    return jobs

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(event,**fields):
    append(HERE/'queue'/'events.jsonl',dict(at=now(),event=event,**fields))
    print(now(),event,fields,flush=True)
def gpu_pids():
    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(x) for x in out.split() if x.isdigit()]
def old_pid():
    try:
        p=int((OLD/'worker.pid').read_text());root=Path('/proc')/str(p)
        if (root/'cwd').resolve()!=OLD.resolve():return None
        args=(root/'cmdline').read_bytes().split(b'\0')
        return p if b'campaign.py' in args and any(b'python' in x for x in args) else None
    except (OSError,ValueError):return None
def resume_previous():
    if (OLD/'metrics.csv').is_file() or old_pid():return
    if not (OLD/'run.sh').is_file():return
    name='vt_depth_20261214'
    for _ in range(10):
        if old_pid() or (OLD/'metrics.csv').exists():return
        if subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode:
            subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(OLD),'bash run.sh'],check=True)
            log('previous_campaign_resumed')
        time.sleep(2)
    if not old_pid() and not (OLD/'metrics.csv').exists():raise RuntimeError('Could not resume previous campaign')

@contextmanager
def device_lease():
    with (OLD/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while gpu_pids():time.sleep(10)
        yield

def run_queue(retry):
    (HERE/'queue').mkdir(exist_ok=True);(HERE/'logs').mkdir(exist_ok=True)
    jobs=make_plan();statepath=HERE/'queue'/'state.json'
    state=read(statepath) if statepath.exists() else {j['id']:{'status':'queued'} for j in jobs}
    def update(j,status,**kw):
        state[j['id']]=dict(status=status,at=now(),**kw);atomic(statepath,state)
    def execute(j,limit=None):
        id_=j['id']; folder=HERE/'runs'/id_
        if (folder/'done.json').exists():
            update(j,'complete');return
        if state[id_]['status']=='failed' and not retry:return
        missing=[s for s in j['requires'] if not (HERE/'runs'/s/'done.json').exists()]
        if missing:
            update(j,'blocked',dependencies=missing);return
        log('start',id=id_,until=limit);last=state[id_].get('micro',8)
        while last>=1:
            update(j,'running',micro=last)
            with (HERE/'logs'/(id_+'.log')).open('a') as out:
                argv=[sys.executable,'-u',str(HERE/'train.py'),id_,'--micro',str(last)]
                if limit:argv+=['--until',str(limit)]
                rc=subprocess.run(argv,stdout=out,stderr=subprocess.STDOUT).returncode
            if rc==0:break
            if rc!=75 or last==1:
                update(j,'failed',exit_code=rc,micro=last);log('failure',id=id_,exit_code=rc);return
            last//=2;log('oom_retry',id=id_,micro=last)
        update(j,'complete' if (folder/'done.json').exists() else 'checkpointed',micro=last)
        log(state[id_]['status'],id=id_)
    receipt=HERE/'queue'/'first_slice.json';atomic(statepath,state)
    if not receipt.exists():
        p=old_pid()
        try:
            if p is not None:
                log('previous_campaign_checkpoint_requested',pid=p)
                os.kill(p,signal.SIGTERM)
                while old_pid()==p:time.sleep(1)
            with device_lease():
                for j in jobs:
                    if j['phase']=='main':
                        execute(j,32);break
                    execute(j)
            atomic(receipt,{'at':now(),'first_job':j['id'],'status':state[j['id']]['status']})
        finally:
            resume_previous()
    if (OLD/'run.sh').is_file() and not (OLD/'metrics.csv').is_file():
        resume_previous();log('waiting_previous_campaign')
        while old_pid() or subprocess.run(['tmux','has-session','-t','=vt_depth_20261214'],capture_output=True).returncode==0:time.sleep(15)
        log('previous_campaign_exited',final_metrics=(OLD/'metrics.csv').exists())
    with device_lease():
        for j in jobs:
            # Respect existing GPU users even between separate jobs.
            while gpu_pids():time.sleep(10)
            execute(j)
            if (HERE/'runs'/j['id']/'done.json').exists() and j['phase'] not in ['smoke','pilot']:
                subprocess.run([sys.executable,str(HERE/'analysis.py')],check=False)
    log('queue_finished',failures=sum(v['status']=='failed' for v in state.values()))

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--plan',action='store_true');args.add_argument('--retry-failed',action='store_true');a=args.parse_args()
    if a.plan:make_plan()
    else:
        (HERE/'queue').mkdir(exist_ok=True)
        with (HERE/'queue'/'worker.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:sys.exit('Queue already active')
            run_queue(a.retry_failed)
