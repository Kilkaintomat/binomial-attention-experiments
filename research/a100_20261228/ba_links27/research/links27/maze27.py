# Queue handoff. The current 04 worker and the exclusive 05 benchmark run unchanged.
if __name__ == '__main__':
    import sys as _sys, os as _os
    from pathlib import Path as _Path
    if _sys.argv[1:] == ['06_tied']:
        _run = _Path(__file__).resolve().parents[2] / 'dist28' / 'start.sh'
        _os.execv('/bin/bash', ['bash', str(_run), 'main'])
from loop27.base import *
from loop27.train import pilots,train,run_group,short,D,E
from loop27.report import report,timings,export
from loop27.speed import C
from loop27.stage import run
def main(stage):
    if stage=='01_A':
        for name in ['parity','A']:
            dest=OUT/(name+'.done.json')
            if not dest.exists():
                run(name)
                put(dest,dict(stage=name,at=time.time()))
        put(OUT/'STATUS.json',dict(state='A complete',done=['parity','A'],queue='ba27_honest'))
    elif stage=='05_cost': C()
    elif stage=='06_tied':
        rates=pilots()
        for m in (X,Y):
            for seed in S:train(m,seed,rates[m],m)
    elif stage=='10_extrapolate':
        run_group('B',[(m,m,{seed:OUT/'train'/m/str(seed)/'best.pt' for seed in S}) for m in (X,Y)])
        D();report('D')
    elif stage=='12_repeats':
        short();E();report('E')
    else:raise ValueError(stage)
if __name__=='__main__':main(sys.argv[1])
