"""Queue utilities. Invoked with the previous research environment as working directory."""
import csv,sys,os,time,statistics as st,math,random,json,datetime as dt
from pathlib import Path
from common18 import read,put,save,table,append,digest
HOME=Path(__file__).resolve().parent
RUN=Path(os.environ.get('ROUTES_RESULTS',HOME/'results'))
PREVIOUS=Path('../post26').resolve()
SEEDS=(11,22,33)
GRID=(32,64,96,128)
DEPTHS=(*range(1,9),12,16,32)
FIXED=[[15,5],[11,4]]
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).isoformat(timespec='seconds')
def path(name):return RUN/('20261226_'+name)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def summary(a):
    s=st.stdev(a) if len(a)>1 else 0.
    mu=st.mean(a)
    out=dict(mean=mu,sd=s,n=len(a))
    if len(a)==3:
        half=4.30265273*s/math.sqrt(3)
        out.update(low=mu-half,high=mu+half)
    return out
def pulse(d,**kw):
    z=dict(at=now(),**kw);put(d/'progress.json',z);print(json.dumps(z,ensure_ascii=False),flush=True)
def done(d,**kw):
    z=dict(at=now(),**kw);put(d/'done.json',z);return z
def frozen(key,value):
    f=RUN/(key+'.json')
    value=json.loads(json.dumps(value))
    if f.exists():assert read(f)==value,(key,'changed selection')
    else:put(f,value)
    return value
def jobargs():
    d=Path(sys.argv[1]);return d,read(d/'spec.json')
def timing(data):
    return st.median(data[100:300]) if len(data)>=300 else None
def checkhash(p,tag):
    a=read(p)
    if a is None:put(p,tag)
    else:assert a==tag
