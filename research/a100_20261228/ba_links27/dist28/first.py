"""Complement the already running 04_fractions without changing the learner."""
import json, os, sys, time
from pathlib import Path
import torch
import vt27 as vt
from common18 import put
lane=os.environ['LANE']
state=Path(os.environ['LOGS'])
assert torch.cuda.device_count()==1
print(time.ctime(),lane,torch.cuda.get_device_name(0),os.environ['DIST_UUID'],flush=True)
plan={'quad0':[('2c',11),('2c',22)],'quad1':[('2c',33),('2d',11)],'solo':[('2d',22),('2d',33)]}
def status(job):
    print(time.ctime(),lane,job,flush=True)
    put(state/'current'/f'{lane}.json',dict(job=job,at=time.time(),lane=lane))
def check():
    if (vt.ROOT/'04_fractions.done').exists() or (vt.V/'extend.json').exists():
        raise SystemExit(0)
    if not (vt.V/'2b_11_500/done.json').exists():return True
    # Only begin work with sufficient lead over the serial stage.
    return False
if lane=='pair':
    for s in vt.SEEDS:
        assert (vt.V/f'2a_{s}_500/done.json').is_file()
        if (vt.V/'2b_33_500/done.json').exists():sys.exit(0)
        status(f'd12.2a.{s}')
        vt.evaluate('2a',s,500,[12])
    status('choose.2a')
    vt.choose('2a',500)
    for s in vt.SEEDS:
        # Leave several depths of seed 33 to the incumbent worker.
        for ds in ([list(vt.DEPTHS)] if s!=33 else [[16,32,24,1,2]]):
            if (vt.V/'2b_33_500/done.json').exists():sys.exit(0)
            if s==33 and (vt.V/'2b_33_500/progress.json').exists() and json.loads((vt.V/'2b_33_500/progress.json').read_text())['step']>180:break
            status(f'eval.2a.{s}.D{ds}')
            vt.evaluate('2a',s,500,ds)
else:
    for index,(arm,s) in enumerate(plan[lane]):
        check()
        if (vt.V/f'{arm}_{s}_500/done.json').exists():continue
        if (vt.V/'2b_33_500').exists():break
        if not index and not check():break
        if index and (vt.V/'2b_22_500/done.json').exists():break
        status(f'train.{arm}.{s}')
        vt.training(arm,s,500)
        assert (vt.V/f'{arm}_{s}_500/done.json').exists()
status('first.completed')
