"""Distributed queue. Children inherit their task's NFS lock until exit."""
import json,os,fcntl,time,subprocess,sys,socket
from pathlib import Path
from plan28 import D,V,STATE,OUT,STAGES,JOBS,LV,ROOT,read,candidates,complete
LANE=os.environ['LANE']
UUID=os.environ['DIST_UUID']
DONE=STATE/'done'
FINAL=STATE/'FINISHED.json'
LOG=STATE/'logs'
CURRENT=STATE/'current'/(LANE+'.json')
HOST=socket.gethostname()
def emit(path,**values):
    doc=dict(at=time.time(),lane=LANE,host=HOST,gpu=UUID,**values)
    tmp=path.with_name(f'.{path.name}.{LANE}.{os.getpid()}.part')
    tmp.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,path)
def log(*a):print(time.strftime('%FT%T%z'),*a,flush=True)
def idle():
    def q(name):
        return subprocess.check_output(['nvidia-smi','-i',UUID,'--query-'+name,'--format=csv,noheader,nounits'],text=True,timeout=25).strip()
    return not q('compute-apps=pid') and int(q('gpu=memory.used'))<100
def params(job):
    env=os.environ.copy()
    cwd=env['BASE']
    if job.startswith(('06','10','12.','12_')):
        cwd=env['LV']
        env.update(LOOP_DEVICE='cuda',REACH_DATA=str(LV/'assets/graphs'),LOOP_OUTPUT='results/loop27',
                  PYTHONPATH=f"{ROOT}/research/links27:{LV}:{LV}/src:{env['STB']}/.runtime/lib")
    return env,cwd
def lead():
    # Only the original dispatcher's child publishes final stage markers.
    assert LANE=='main'
    done=complete()
    assert set(JOBS)<=done and {'@04','@05'}<=done
    assert (OUT/'REPORT_BOV_SMALL_RU.md').is_file()
    for stage in STAGES:
        rec=read(DONE/(stage+'.json'))
        assert rec and rec['job']==stage
        f=OUT/(stage+'.done')
        if stage!='06_tied' and not f.exists():
            emit(f,job=stage,source='dist28',completed=rec)
    emit(FINAL,stages=STAGES,units=len(JOBS))
    log('handoff to original supervisor')
def process(job,lock,attempt):
    path=LOG/(job+'.log')
    birth=time.time()
    env,cwd=params(job)
    fds=(lock.fileno(),)+( (8,9) if job=='10_extrapolate' else () )
    log('run',job,attempt)
    with path.open('a') as out:
        p=subprocess.Popen([sys.executable,'-Bu',str(D/'work28.py'),job],cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT,pass_fds=fds)
        while True:
            emit(CURRENT,job=job,status='running',attempt=attempt,started=birth,pid=p.pid)
            try:ret=p.wait(timeout=45);break
            except subprocess.TimeoutExpired:pass
    elapsed=round(time.time()-birth,2)
    if ret:
        log('failure',job,attempt,ret)
        emit(STATE/'errors'/(job+'.json'),job=job,code=ret,attempt=attempt,seconds=elapsed)
    else:
        emit(DONE/(job+'.json'),job=job,seconds=elapsed,attempt=attempt)
        log('finished',job,elapsed)
def take(job):
    with (STATE/'locks'/(job+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        # The result is checked under the same lock, including after an NFS cache miss.
        if (DONE/(job+'.json')).exists():return False
        er=read(STATE/'errors'/(job+'.json'),{})
        attempt=er.get('attempt',0)+1
        if attempt>3 or time.time()-er.get('at',0)<90:return False
        if job not in candidates(LANE):return False
        if not idle():return False
        process(job,lock,attempt)
        return True
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUID
    if LANE=='main':
        for f in (8,9):os.fstat(f)
        assert (OUT/'05_cost.done').exists() and (OUT/'04_fractions.done').exists()
    log('online',LANE,HOST,UUID)
    while not FINAL.exists():
        if (STATE/('PAUSE.'+LANE)).exists():
            emit(CURRENT,status='paused');time.sleep(30);continue
        done=complete()
        if '12a_ov' in done and set(JOBS)<=done and LANE=='main':
            lead();break
        if not idle():
            emit(CURRENT,status='waiting for exclusive GPU')
            time.sleep(45);continue
        for job in candidates(LANE,done):
            if take(job):break
        else:
            emit(CURRENT,status='waiting',completed=len(set(JOBS)&done),total=len(JOBS))
            time.sleep(23)
    emit(CURRENT,status='finished')
if __name__=='__main__':run()
