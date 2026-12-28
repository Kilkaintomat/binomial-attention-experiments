"""Checkpoint an active training job, run the owner's follow-up on the same GPU, then resume."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .restore import ROOT,read,save


def trainer_pid():
    matches=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=(p/'cmdline').read_bytes().split(b'\0')
            if b'maze_transfer.train' in args and (p/'cwd').resolve()==Path.cwd():
                matches.append(int(p.name))
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    if len(matches)>1:
        raise RuntimeError('More than one training job is active')
    return matches[0] if matches else None


def run(deadline):
    os.environ.update(TRANSPORT_DEDICATED_GPU='1',TRANSPORT_OUTPUT_ROOT=str(ROOT/'stock'))
    log=ROOT/'horizon_extension/interlude.json'
    pid=trainer_pid()
    before=read(ROOT/'queue_state.json')
    if not pid and before.get('status')=='running':
        raise RuntimeError('Start the interlude at a training boundary')
    if pid:
        os.kill(pid,signal.SIGTERM)
    with (ROOT/'gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rec={'requested_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prior_job':before}
        if pid:
            directory=ROOT/'training'/before['method']/f"seed_{before['seed']}"
            result=read(directory/'result.json')
            assert (directory/'checkpoint_last.pt').is_file() and result['status'] in ('completed','budget_paused','paused')
            rec.update(paused_after_update=result['step'],training_source_sha256=result['source_sha256'])
        save(log,rec)
        try:
            subprocess.run([sys.executable,'-u','-m','maze_transfer.horizon','compute'],check=True)
            rec['extension_status']='completed'
        except subprocess.CalledProcessError as error:
            rec.update(extension_status='failed',returncode=error.returncode)
        finally:
            rec['resume_requested_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            save(log,rec)
    with (ROOT/'queue.log').open('a',buffering=1) as out:
        subprocess.run([sys.executable,'-u','-m','maze_transfer.queue','--deadline',str(deadline)],
                       stdout=out,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deadline',required=True,type=float)
    run(p.parse_args().deadline)
