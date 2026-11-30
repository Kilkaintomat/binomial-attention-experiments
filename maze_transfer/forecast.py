"""Estimate remaining rental from observed per-condition full-schedule training speed."""
from datetime import datetime,timezone
from pathlib import Path
import statistics
from .restore import ROOT,read,save

METHODS=('MAGNA-graph','Diffuser-seq','F4-seq','F4-mix','F4-pool8')


def run():
    now=datetime.now(timezone.utc)
    rental=read(ROOT/'environment/rental.json')
    start=datetime.fromisoformat(rental['reference_utc'].replace('Z','+00:00'))
    remaining=(rental['queue_cutoff_epoch']-now.timestamp())/3600
    spent=(now-start).total_seconds()/3600*rental['rate_rub_per_hour']
    conditions={}
    for method in METHODS:
        runs=[]
        for d in (ROOT/'training'/method).glob('seed_*'):
            if (d/'progress.json').is_file():
                p=read(d/'progress.json')
                step=p['step']
                elapsed=p['elapsed_seconds']
                result=read(d/'result.json') if (d/'result.json').exists() else {}
                if result.get('step',0)>=step:
                    step=result['step']
                    elapsed=result['elapsed_seconds']
                if step>=250:
                    runs.append((step,elapsed))
        samples=[elapsed/step for step,elapsed in runs if step==30000] or [elapsed/step for step,elapsed in runs]
        speed=statistics.median(samples) if samples else None
        updates=150000-sum(step for step,_ in runs)
        conditions[method]=dict(finished=sum(step==30000 for step,_ in runs),updates_remaining=updates,
                seconds_per_update=speed,training_hours_remaining=updates*speed/3600 if speed else None)
    unknown=[m for m,c in conditions.items() if c['seconds_per_update'] is None]
    result=dict(utc=now.isoformat(),conditions=conditions,unprofiled=unknown,
                estimated_hours_in_rental=remaining,estimated_rub_since_owner_message=spent,
                estimated_credit_rub=rental['owner_reported_remaining_rub']-spent,
                estimate_from_profiled_conditions_hours=sum(c['training_hours_remaining'] or 0 for c in conditions.values()),
                excludes='unprofiled conditions, future setup and separate transfer evaluation; actual provider ledger unavailable')
    save(ROOT/'forecast.json',result)
    return result


if __name__=='__main__':
    print(run())
