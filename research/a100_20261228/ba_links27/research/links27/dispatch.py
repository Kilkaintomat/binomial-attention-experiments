"""One queue. No writes in predecessor training directories."""
import os,sys,subprocess,fcntl,json,datetime,time,traceback
from pathlib import Path
from common18 import read,put
H,R,V,B=[Path(os.environ[k]) for k in ('LINKS','ROUTES','LV','BASE')]
HERE=H/'research/links27'
OUT=H/'results'; PRE=R/'results'; LOUT=V/'results/loop27'
ORDER=['01_A','02_R64','03_links','04_fractions','05_cost','06_tied','07_gate','08_legacy','09_neighbors','10_extrapolate','11_phrases','12_repeats','12a_ov']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(timespec='seconds')
def state(status,stage=None,**extra):
    z=dict(at=now(),status=status,stage=stage,done=[x for x in ORDER if (OUT/f'{x}.done').exists()],**extra)
    put(H/'STATUS.json',z)
    if stage in ORDER[:1] or status in ('waiting','blocked','finished'):
        put(LOUT/'STATUS.json',dict(at=now(),state=status,stage=stage,queue='ba27_honest',done=[x for x in ('parity','A') if (LOUT/f'{x}.done.json').exists()]))
    print(z,flush=True)
def gpu(opt):
    return subprocess.check_output(['nvidia-smi',opt,'--format=csv,noheader'],text=True,timeout=30).strip()
def wait():
    while True:
        r=read(PRE/'handoff_links27.json',{})
        if r:
            assert r['controls']==[11,22,33] and all((PRE/f'20261226_1_controls_{s}/done.json').exists() for s in r['controls']),r
            try:fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:
                try:
                    if not gpu('--query-compute-apps=pid') and 'A100' in gpu('--query-gpu=name'):return
                except (OSError,subprocess.SubprocessError):pass
                fcntl.flock(8,fcntl.LOCK_UN)
        state('waiting',ORDER[0],predecessor='1.3',active=read(R/'STATUS.json',{}).get('active'))
        time.sleep(45)
def worker(stage):
    lv=stage[:2] in ('01','02','05','06','10','12') and stage!='12a_ov'
    env=dict(os.environ)
    if lv:
        env.update(LOOP_DEVICE='cuda',REACH_DATA=str(V/'assets/graphs'),LOOP_OUTPUT='results/loop27',
             PYTHONPATH=f"{HERE}:{V}:{V}/src:{os.environ['STB']}/.runtime/lib")
    else:env.update(ROUTES_RESULTS=str(OUT/'legacy'))
    script={'01':'maze27','02':'stability27','03':'vt27','04':'vt27','05':'maze27','06':'maze27','07':'vt27','08':'text27','09':'text27','10':'maze27','11':'vt27','12':'maze27','12a':'ov27'}[stage.split('_')[0]]
    cmd=[sys.executable,'-Bu',str(HERE/(script+'.py')),stage]
    for attempt in (1,2):
        state('running',stage,attempt=attempt)
        with (OUT/(stage+'.log')).open('a') as f:
            p=subprocess.Popen(cmd,cwd=V if lv else B,env=env,stdout=f,stderr=subprocess.STDOUT,pass_fds=(8,9))
            while p.poll() is None:
                try:p.wait(120)
                except subprocess.TimeoutExpired:state('running',stage,attempt=attempt,pid=p.pid)
        if p.returncode==0:
            put(OUT/(stage+'.done'),dict(at=now(),attempt=attempt));return
        if stage=='01_A' and (LOUT/'parity_cuda.json').exists() and not (LOUT/'parity.done.json').exists():break
        if attempt==1:time.sleep(20)
    raise RuntimeError(f'{stage} exit {p.returncode}')
def run():
    OUT.mkdir(exist_ok=True)
    if (OUT/'final.json').exists():return
    state('waiting',ORDER[0],predecessor='1.3')
    wait()
    for name in ('code.sha256','inputs.sha256','cache.sha256'):
        subprocess.run(['sha256sum','-c','--quiet',name],cwd=V,check=True)
    for stage in ORDER:
        if (OUT/(stage+'.done')).exists():continue
        manifest='first.sha256' if stage=='01_A' else 'ready.sha256'
        while not (H/manifest).is_file():state('waiting for verified package',stage);time.sleep(30)
        subprocess.run(['sha256sum','-c','--quiet',manifest],cwd=H,check=True)
        worker(stage)
    put(OUT/'final.json',dict(at=now(),order=ORDER));state('finished')
if __name__=='__main__':
    os.fstat(8);os.fstat(9)
    try:run()
    except Exception as e:
        state('blocked',read(H/'STATUS.json',{}).get('stage'),reason=repr(e)[:250]);traceback.print_exc();sys.exit(1)
