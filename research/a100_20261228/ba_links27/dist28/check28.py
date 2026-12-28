"""Scheduling tests, including no-device dry run and dependency checks."""
import sys,os,subprocess
from pathlib import Path
from plan28 import *
def simulate():
    for delay in (0,1,6,19,64,200):
        done=set()
        claimed=set()
        order=[]
        for tick in range(500):
            if tick>=delay:done.update(('@04','@05'))
            for lane in ['pair','solo','quad0','quad1','main']:
                if lane=='main' and '@05' not in done:continue
                options=candidates(lane,done,[])
                if not options:continue
                j=options[0]
                assert j not in claimed and set(JOBS[j][1])<=done
                assert j!='12a_ov' or done==set(JOBS)-{'12a_ov'}|{'@04','@05'}
                if j=='10_extrapolate':assert lane=='main' and '06_tied' in done
                claimed.add(j);order.append(j);done.add(j)
            if set(JOBS)<=done:break
        assert set(JOBS)==claimed and order[-1]=='12a_ov'
        assert len([j for j in claimed if j.startswith('09.fit.')])==15
        assert len([j for j in claimed if j.startswith('06.fit.')])==10
        assert len([j for j in claimed if j.startswith('12.fit.')])==15
        assert len([j for j in claimed if j.startswith('11.')])==55
    print(len(JOBS),'tasks, six scheduling simulations passed')
def check():
    import agent
    simulate()
    assert (OUT/'03a_dory.done').exists() and (OUT/'03_links.done').exists()
    for trial,code in [
        ('06.pilots',"""import maze27
from loop27 import train as tr
from loop27.base import OUT as lout
assert (Path.cwd()/lout).resolve()==(LV/'results/loop27').resolve()
assert tuple(tr.S)==LOOP and tuple(tr.EX)==EX and (tr.X,tr.Y)==MODELS and (tr.R,tr.Y,tr.F)==EXTRA
print('loop inputs OK',lout)"""),
        ('11.2.zero',"""import vt27 as vt, ov27, text27 as txt
from work28 import seedcheck
assert txt.RUN.resolve()==(OUT/'legacy').resolve(),txt.RUN
assert vt.V==V and vt.SEEDS==S
seedcheck(vt,'2a',500)
for s in S: assert (V/f'1a_{s}_500/adapter.pt').exists()
print('VT, KIN and text Maze inputs OK')""")]:
        env,cwd=agent.params(trial)
        env['CUDA_VISIBLE_DEVICES']=''
        subprocess.run([sys.executable,'-Bu','-c',"import sys;sys.path.insert(0,"+repr(str(D))+");from plan28 import *\n"+code],env=env,cwd=cwd,check=True)
if __name__=="__main__":
    if len(sys.argv)>1:check()
    else:simulate()
