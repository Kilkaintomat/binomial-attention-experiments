"""Rebuild the owner's local report whenever a verified training or evaluation group finishes."""
import datetime
import time
from .forecast import run as forecast
from .restore import ROOT,read,save
from .report import build


def monitor():
    last=-1
    last_stall=False
    while True:
        status=read(ROOT/'backup_status.json')
        queue=status['queue']
        count=status['verified_jobs']
        now=datetime.datetime.now(datetime.timezone.utc)
        stale=now.timestamp()-datetime.datetime.fromisoformat(status['verified_utc']).timestamp()>360
        if stale!=last_stall:
            print(now.isoformat(),'backup stale' if stale else 'backup resumed',flush=True)
        last_stall=stale
        if count!=last:
            build()
            f=forecast()
            print(now.isoformat(),count,'verified jobs',queue['status'],queue.get('method',''),queue.get('seed',''),
                  'unprofiled',f['unprofiled'],'known training hours',round(f['estimate_from_profiled_conditions_hours'],2),flush=True)
            last=count
        if queue['status'] in ('completed','failed','budget_paused'):
            interlude=ROOT/'horizon_extension/interlude.json'
            temporary=(queue['status']=='budget_paused' and interlude.exists() and 'resume_requested_utc' not in read(interlude))
            if not temporary:
                build()
                forecast()
                print(now.isoformat(),'terminal',queue,flush=True)
                return
        time.sleep(30)


if __name__=='__main__':
    monitor()
