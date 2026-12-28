"""Build reports and verified delivery archives on the rental, independently of the owner laptop."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from .forecast import run as forecast
from .package import package
from .report import build
from .restore import ROOT,read,save,sha
from .tables import OUT
from .verify_weights import verify

DELIVERY=ROOT/'delivery'
STATUS=DELIVERY/'STATUS.json'


def snapshot(primary,queue,pack=False,terminal=False):
    if (ROOT/'rank_source/manifests').is_dir():
        verify(ROOT/'rank_source')
    else:
        verify()
    forecast()
    if terminal:
        now=datetime.datetime.now(datetime.timezone.utc)
        rental=read(ROOT/'environment/rental.json')
        start=datetime.datetime.fromisoformat(rental['reference_utc'].replace('Z','+00:00'))
        elapsed=(now-start).total_seconds()/3600
        save(ROOT/'billing_status.json',dict(moscow=now.astimezone(ZoneInfo('Europe/Moscow')).isoformat(),
             queue_status=queue['status'],hours_since_credit=elapsed,estimated_cost_rub=elapsed*rental['rate_rub_per_hour'],
             actual_charge_rub=None,instance_reachable=True,rate_rub_per_hour=rental['rate_rub_per_hour']))
    build()
    verified=read(OUT/'verification.json')
    if queue['status']=='completed' and not verified['complete']:
        raise ValueError('Queue finished before all declared evaluations were verified')
    shutil.copy2('REPORT_MAZE_TRANSFER_RU.md',primary/'REPORT_MAZE_TRANSFER_RU.md')
    shutil.copy2('MAZE_TRANSFER_RUNBOOK_RU.md',primary/'MAZE_TRANSFER_RUNBOOK_RU.md')
    shutil.copytree(OUT,primary/OUT,dirs_exist_ok=True)
    DELIVERY.mkdir(parents=True,exist_ok=True)
    shutil.copy2('REPORT_MAZE_TRANSFER_RU.md',DELIVERY/'REPORT_MAZE_TRANSFER_RU.md')
    if terminal:
        subprocess.run(['git','add','--','REPORT_MAZE_TRANSFER_RU.md','MAZE_TRANSFER_RUNBOOK_RU.md',str(OUT)],check=True)
        dirty=subprocess.run(['git','diff','--cached','--quiet']).returncode
        if dirty==1:
            subprocess.run(['git','-c','user.name=Maze experiment runner','-c','user.email=maze-runner@localhost',
                            'commit','-m','Save validated Maze transfer results at queue completion'],check=True)
        elif dirty:
            raise RuntimeError('Unable to inspect export checkout')
    if pack:
        package(DELIVERY,partial=not verified['complete'])
    archive=DELIVERY/'maze-transfer-evidence.tar.gz'
    previous=read(STATUS) if STATUS.exists() else {}
    info=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),queue_status=queue['status'],
             stage=queue.get('stage'),seed=queue.get('seed'),method=queue.get('method'),complete=verified['complete'],
             verified_main_evaluations=verified['verified_evaluations'],expected_main_evaluations=verified['expected_evaluations'],
             higher_horizons=read(ROOT/'horizon_extension/verification.json'),archive_exists=archive.is_file(),
             archived_main_evaluations=verified['verified_evaluations'] if pack else previous.get('archived_main_evaluations'),
             archive_sha256=sha(archive) if pack and archive.is_file() else previous.get('archive_sha256'),
             copy_verified=bool(pack) or previous.get('copy_verified',False),terminal=terminal)
    save(STATUS,info)
    print(info['utc'],info['queue_status'],info['verified_main_evaluations'],info['archived_main_evaluations'],flush=True)
    return info


def queue_is_alive():
    with (ROOT/'gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def restart_missing_queue(primary,deadline):
    result=subprocess.run(['tmux','has-session','-t','=maze-transfer'],capture_output=True)
    if result.returncode:
        raise RuntimeError('Start the rental supervisor inside the maze-transfer tmux session')
    command=(f'cd {primary} && exec env TRANSPORT_DEDICATED_GPU=1 TRANSPORT_OUTPUT_ROOT=transfer_runs/stock '
             f'.venv/bin/python -u -m maze_transfer.queue --deadline {int(deadline)} >> transfer_runs/queue.log 2>&1')
    subprocess.run(['tmux','new-window','-d','-t','maze-transfer:','-n','queue-recovered',command],check=True)


def watch(primary,initial_archive):
    if Path.cwd().resolve()==primary or (primary/'transfer_runs').resolve()!=ROOT.resolve():
        raise ValueError('Use an independent report checkout sharing just the experiment directory')
    last_count=-1
    last_stage=None
    missing_since=None
    recoveries=0
    while True:
        queue=read(ROOT/'queue_state.json')
        count=len(list((ROOT/'jobs').glob('*.json')))
        terminal=queue['status'] in ('completed','budget_paused','failed')
        live=queue_is_alive()
        if terminal and not live:
            snapshot(primary,queue,pack=True,terminal=True)
            return
        if queue['status'] in ('running','job_saved') and not live:
            missing_since=missing_since or time.monotonic()
            if time.monotonic()-missing_since>=75:
                deadline=read(ROOT/'environment/rental.json')['queue_cutoff_epoch']
                if time.time()>=deadline-120 or recoveries>=2:
                    stopped=dict(queue,status='budget_paused' if time.time()>=deadline-120 else 'failed',
                                 reason='GPU queue exited without a terminal status')
                    save(ROOT/'queue_state.json',stopped)
                    continue
                restart_missing_queue(primary,deadline)
                recoveries+=1
                missing_since=None
        else:
            missing_since=None
        if count!=last_count:
            stage=queue.get('stage')
            archive_now=(last_count==-1 and initial_archive) or (last_stage is not None and stage!=last_stage)
            snapshot(primary,queue,pack=archive_now)
            last_count=count
            last_stage=stage
        time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',required=True,type=Path)
    parser.add_argument('--archive-now',action='store_true')
    args=parser.parse_args()
    watch(args.primary.resolve(),args.archive_now)
