from pathlib import Path
import os,sys,time,json,csv,math,statistics as st,datetime as dt
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('STABILITY_RESULTS',HERE/'results'/'20261226_attn_stability'))
PREVIOUS=Path('../post26').resolve()
ROUTES=Path(os.environ.get('ROUTES',HERE.parent/'routes26')).resolve()
SEEDS=(11,22,33)
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).isoformat(timespec='seconds')
def read(p,default=None):return json.loads(p.read_text()) if p.is_file()else default
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.part');t.write_text(x);t.replace(p)
def put(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p):
    if not p.is_file():return []
    with p.open()as f:return list(csv.DictReader(f))
def table(p,x):
    if not x:return
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.part')
    with t.open('w')as f:
        w=csv.DictWriter(f,fieldnames=x[0].keys(),lineterminator='\n');w.writeheader();w.writerows(x)
    t.replace(p)
def progress(d,**kw):
    put(d/'progress.json',dict(at=now(),**kw));print(now(),kw,flush=True)
def done(d,**kw):
    put(d/'done.json',dict(at=now(),**kw))
def log(msg):
    with (HERE/'events.log').open('a')as f:f.write(now()+' '+msg+'\n')
    print(now(),msg,flush=True)
def path(name):return OUT/name
def mean(xs):return st.mean(xs) if xs else float('nan')
