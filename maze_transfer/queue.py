"""Serialize all GPU jobs and resume at verified checkpoints after a restart."""
import argparse
import datetime
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .restore import ROOT, PROTOCOL, read, save, sha

SEEDS=read(PROTOCOL)['seeds']
MODELS=('MAGNA-graph','Diffuser-seq','F4-seq')
DFS=('dfs8','dfs12','dfs16')
WILSON=('wilson8','wilson12','wilson16')


def launch(module,*args):
    cmd=[sys.executable,'-u','-m','maze_transfer.'+module,*map(str,args)]
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)


def state(status,**info):
    save(ROOT/'queue_state.json',dict(status=status,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        free_bytes=shutil.disk_usage(ROOT).free,**info))


def evaluate(method,seed,sets,rs):
    launch('evaluate','--method',method,'--seeds',seed,'--sets',*sets,'--horizons',*rs)


def expected_seconds(method,step):
    profiles=sorted((ROOT/'training'/method).glob('seed_*/result.json'))
    completed=[read(p) for p in profiles if read(p)['status']=='completed']
    if completed:
        speed=sum(p['elapsed_seconds']/p['step'] for p in completed)/len(completed)
    else:
        profiles=sorted((ROOT/'training'/method).glob('seed_*/profile250.json'))
        if not profiles:
            return None
        speed=read(profiles[0])['seconds_per_update']
    return (30000-step)*speed


def run(deadline):
    plan=[]
    for seed in SEEDS:
        plan.append((1,'F4-graph',seed,DFS,(16,32),False))
    for stage,methods in [(2,MODELS),(3,('F4-mix','F4-pool8'))]:
        for seed in SEEDS:
            for method in methods:
                plan.append((stage,method,seed,DFS,(16,32),True))
    for seed in SEEDS:
        for method in ('F4-graph',*MODELS):
            plan.append((4,method,seed,WILSON,(16,32),False))
    for seed in SEEDS:
        for method in ('F4-graph','F4-uniform','R64-one',*MODELS):
            sets=('dfs8','long8') if method in ('F4-uniform','R64-one') else ('long8',)
            plan.append((5,method,seed,sets,(64,) if method=='R64-one' else (16,32),False))
    launch('check_backends')
    for stage,method,seed,sets,rs,needs_train in plan:
        tag=f'{stage}_{method}_{seed}'
        marker=ROOT/'jobs'/f'{tag}.json'
        if marker.exists():
            old=read(marker)
            if all(Path(p).is_file() and sha(p)==h for p,h in old['files'].items()):
                continue
        job=dict(stage=stage,method=method,seed=seed,deadline_epoch=deadline)
        if time.time()>=deadline-120:
            state('budget_paused',**job)
            return
        state('running',**job)
        if needs_train:
            directory=ROOT/'training'/method/f'seed_{seed}'
            result_path=directory/'result.json'
            last=directory/'checkpoint_last.pt'
            def training(target=None):
                args=['--method',method,'--seed',seed,'--deadline',deadline]
                if last.exists():
                    args+=['--resume',last]
                if target:
                    args+=['--stop-after',target]
                launch('train',*args)
            if not (directory/'profile250.json').exists():
                training(250)
            result=read(result_path) if result_path.exists() else {'step':0,'status':'running'}
            if result['status']!='completed':
                remaining=expected_seconds(method,result['step'])
                if time.time()>=deadline-120 or (remaining is not None and remaining+120>deadline-time.time()):
                    state('budget_paused',remaining_job_seconds=remaining,checkpoint=str(last),**job)
                    return
                training()
            result=read(result_path)
            if result['status']!='completed':
                state('budget_paused',checkpoint=str(last),**job)
                return
        evaluate(method,seed,sets,rs)
        files={}
        for name in sets:
            for r in rs:
                path=ROOT/'evaluations'/method/f'seed_{seed}'/name/f'r{r}'/'summary.json'
                assert read(path)['objects']==1000
                files[str(path)]=sha(path)
                obj=path.with_name('objects.npz')
                files[str(obj)]=read(path)['objects_sha256']
                assert sha(obj)==files[str(obj)]
        if needs_train:
            pr=read(directory/'provenance.json')
            files[str(directory/'checkpoint_best.pt')]=pr['checkpoint_sha256']
            files[str(last)]=pr['last_sha256']
        save(marker,dict(**job,files=files))
        state('job_saved',**job)
    state('completed',completed_jobs=len(plan),deadline_epoch=deadline)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deadline',type=float,required=True,help='authorized rental cutoff as Unix epoch')
    args=p.parse_args()
    os.environ.update(TRANSPORT_DEDICATED_GPU='1',TRANSPORT_OUTPUT_ROOT=str(ROOT/'stock'))
    with (ROOT/'gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            run(args.deadline)
        except Exception as error:
            previous=read(ROOT/'queue_state.json') if (ROOT/'queue_state.json').exists() else {}
            state('failed',last_job=previous,error=repr(error))
            raise
