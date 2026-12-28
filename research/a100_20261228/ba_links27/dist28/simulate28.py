"""Exercise five competing clients with a disposable CPU stub, no SSH or GPU."""
import json,os,sys,subprocess,tempfile,shutil,time
from pathlib import Path
src=Path(__file__).parent.resolve()
stub="""import sys,os,time,pathlib
p=pathlib.Path(os.environ['DIST'])/'records'/sys.argv[1]
with p.open('x') as out:out.write(os.environ['LANE'])
time.sleep(0.012)
"""
with tempfile.TemporaryDirectory(dir=src) as tmp:
    root=Path(tmp);d=root/'dist';out=root/'results';s=d/'state'
    for k in ('done','current','logs','errors','locks'): (s/k).mkdir(parents=True)
    (d/'records').mkdir();out.mkdir()
    for f in ('04_fractions.done','05_cost.done','REPORT_BOV_SMALL_RU.md'):(out/f).touch()
    for f in ('agent.py','plan28.py'):shutil.copy2(src/f,d/f)
    (d/'work28.py').write_text(stub)
    runner="""import agent,os
agent.idle=lambda: True
for i in [8,9]:os.dup2(os.open(os.devnull,os.O_RDONLY),i)
import time
delay=time.sleep
agent.time.sleep=lambda x:delay(.03)
agent.run()
"""
    procs=[]
    for name in ['main','solo','pair','quad0','quad1']:
        env=dict(os.environ,DIST=str(d),LINKS=str(root),BASE=str(root),LV=str(root),STB=str(root),LANE=name,CUDA_VISIBLE_DEVICES='STUB',DIST_UUID='STUB')
        procs.append(subprocess.Popen([sys.executable,'-B','-c',runner],cwd=d,env=env,stdout=subprocess.DEVNULL))
    for p in procs:assert p.wait(timeout=45)==0
    assert (s/'FINISHED.json').is_file()
    assert not list((s/'errors').iterdir())
    files=list((d/'records').iterdir())
    assert len(files)==105
    print('Workers', {n:sum(x.read_text()==n for x in files) for n in ('main','solo','pair','quad0','quad1')},'unique',len(files))
