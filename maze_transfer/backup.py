"""Mirror selected run outputs from the authorized machine and verify completed job hashes."""
import argparse
import datetime
import os
import shlex
import subprocess
import time
from pathlib import Path

from .restore import ROOT,read,save,sha
from .tables import summarize


def snapshot(args):
    ssh=['ssh','-p',str(args.port),'-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=15',
         '-o','ServerAliveCountMax=3']
    if args.known_hosts:
        ssh+=['-o',f'UserKnownHostsFile={args.known_hosts}']
    base=args.remote.rstrip('/')+'/transfer_runs'
    names=('jobs','queue_state.json','queue.log','environment','training','evaluations','smoke','stage1.log')
    if args.horizons:
        names+=('horizon_extension','horizons.log')
    sources=[f'{args.host}:{base}/{name}' for name in names]
    subprocess.run(['rsync','-a','--exclude=*.tmp','-e',shlex.join(ssh),*sources,str(ROOT)+'/'],check=True)
    count=0
    checks=0
    for p in sorted((ROOT/'jobs').glob('*.json')):
        marker=read(p)
        for name,expected in marker['files'].items():
            if sha(name)!=expected:
                raise ValueError(f'Checksum differs for {name}')
            checks+=1
        count+=1
    state=read(ROOT/'queue_state.json')
    progress={}
    if 'method' in state:
        p=ROOT/'training'/state['method']/f"seed_{state['seed']}"/'progress.json'
        if p.exists():
            progress=read(p)
    now=datetime.datetime.now(datetime.timezone.utc)
    record={'verified_utc':now.isoformat(),'verified_jobs':count,'verified_files':checks,'queue':state,'progress':progress}
    previous=read(ROOT/'backup_status.json') if (ROOT/'backup_status.json').exists() else {}
    if count!=previous.get('verified_jobs') or state['status'] in ('completed','budget_paused','failed'):
        summarize()
    save(ROOT/'backup_status.json',record)
    print(now.isoformat(),count,state['status'],state.get('method',''),state.get('seed',''),progress.get('step',''),flush=True)
    if args.horizons and state['status']=='budget_paused':
        interlude=ROOT/'horizon_extension/interlude.json'
        if interlude.is_file() and 'resume_requested_utc' not in read(interlude) and time.time()<state['deadline_epoch']-120:
            return 'horizon_extension'
    return state['status']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--known-hosts')
    p.add_argument('--horizons',action='store_true',help='also mirror the requested higher-horizon extension')
    p.add_argument('--remote',default=os.environ.get('MAZE_REMOTE_REPO','binomial-attention-experiments'))
    p.add_argument('--watch',type=int,default=0,help='seconds between backups; 0 for a single pass')
    a=p.parse_args()
    while True:
        try:
            status=snapshot(a)
        except (OSError,subprocess.SubprocessError,ValueError) as error:
            print(datetime.datetime.now(datetime.timezone.utc).isoformat(),type(error).__name__,str(error),flush=True)
            if not a.watch:
                raise
        else:
            if not a.watch or status in ('completed','budget_paused','failed'):
                break
        time.sleep(a.watch)
