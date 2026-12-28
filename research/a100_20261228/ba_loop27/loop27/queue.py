"""Only read predecessor receipts. Never take the shared GPU lock while waiting."""
import datetime,fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
from transport_reasoning.config import write_json as put
HOME=Path.cwd().parent
OUT=Path('results/loop27')
PREV=[HOME/'ba_after22/research/post26/STATUS.json',HOME/'ba_routes26/research/routes26/results/final.json',
      HOME/'ba_stability26/research/attn_stability/results/20261226_attn_stability/final.json']
STAGES=['parity','A','C','short','B','D','E']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(timespec='seconds')
def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def status(state,**kw):
    obj=dict(at=now(),state=state,done=[x for x in STAGES if (OUT/f'{x}.done.json').is_file()],**kw)
    put(OUT/'STATUS.json',obj);print(json.dumps(obj,ensure_ascii=False),flush=True)
def gpu(arg):
    return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader'],text=True,timeout=25).strip()
def pending():
    return [k for k,p in zip(('ba26_queue','ba26_routes','ba26_stability'),PREV)
            if not (read(p).get('status') in ('finished','finished with errors') if p==PREV[0] else bool(read(p)))]
def wait():
    while True:
        dep=pending()
        if dep:status('waiting',predecessors=dep)
        else:
            try:fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:status('waiting for GPU lock')
            else:
                try:
                    if not pending() and not gpu('--query-compute-apps=pid') and 'A100' in gpu('--query-gpu=name'):return
                except (OSError,subprocess.SubprocessError):pass
                fcntl.flock(8,fcntl.LOCK_UN);status('waiting for idle A100')
        time.sleep(60)
def main():
    os.fstat(8);os.fstat(9)
    if (OUT/'final.json').exists():return
    wait()
    for name in ('code.sha256','inputs.sha256','cache.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',name],check=True)
    for stage in STAGES:
        receipt=OUT/f'{stage}.done.json'
        if receipt.is_file():continue
        for attempt in range(1,3):
            status('running',stage=stage,attempt=attempt)
            with (OUT/f'{stage}.log').open('a') as f:
                p=subprocess.Popen([sys.executable,'-Bu','-m','loop27.stage',stage],stdout=f,stderr=subprocess.STDOUT,pass_fds=(8,9))
                while p.poll() is None:
                    try:p.wait(timeout=180)
                    except subprocess.TimeoutExpired:status('running',stage=stage,attempt=attempt)
            if p.returncode==0:break
            if stage=='parity' and (OUT/'parity_cuda.json').exists():break
            if attempt==1:time.sleep(30)
        if p.returncode:
            status('blocked',stage=stage,code=p.returncode);return 1
        put(receipt,dict(stage=stage,at=now()))
        status('complete',stage=stage)
    put(OUT/'final.json',dict(at=now(),timing_errors=len(list((OUT/'time_errors').glob('*.json')))))
    status('finished')
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        status('blocked',reason=repr(e)[:160]);traceback.print_exc();sys.exit(1)
