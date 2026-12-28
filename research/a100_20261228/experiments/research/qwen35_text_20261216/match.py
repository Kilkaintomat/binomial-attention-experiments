"""Time matching, independent of validation scores. Calibrate only on training traces."""
import json, statistics, itertools
from pathlib import Path
from train import run,atomic

root=Path('runs')
def seconds(j):
    t=[json.loads(line) for line in (root/j['name']/'trace.jsonl').read_text().splitlines()]
    return statistics.median((b['seconds']-a['seconds'])/25 for a,b in zip(t,t[1:]) if b['step']-a['step']==25 and a['step']>=25)
def total(j):
    return json.loads((root/j['name']/'done.json').read_text())['seconds']

def main():
    jobs=json.loads(Path('A.json').read_text())+json.loads(Path('B.json').read_text())
    extra=[];comparisons=[]
    for a,b in zip(jobs[::2],jobs[1::2]):
        assert a['seed']==b['seed'] and a['name']==b['pair']
        slow,fast=sorted([a,b],key=seconds,reverse=True)
        ratio=seconds(slow)/seconds(fast)
        # Match to the slower method's budget; reuse that run and train the other on a full new schedule.
        # Avoid automatic expansion if the calibration is not credible.
        if ratio>1.5:
            comparisons.append(dict(status='calibration_outlier',names=[a['name'],b['name']],ratio=ratio))
            continue
        if ratio>1.02:
            fast=dict(fast,steps=round(fast['steps']*ratio),name='T-'+fast['name'],pair=None)
            extra.append(fast)
        comparisons.append(dict(names=[slow['name'],fast['name']],ratio=ratio))
    for j in jobs:
        if j['r']==4 and (j['name'].startswith('A-F') or j['task']=='vt'):
            extra.append(dict(j,name='L-'+j['name'],scope='last'))
    atomic(root/'extra.json',extra)
    for j in extra:run(j,root)
    for item in comparisons:
        if 'status' not in item:
            a,b=item['names']
            times=[json.loads((root/j/'done.json').read_text())['seconds'] for j in (a,b)]
            item.update(times=times,status='within_5pct' if max(times)/min(times)<=1.05 else 'outside_5pct')
    atomic(root/'time_pairs.json',comparisons)
if __name__=='__main__':main()
