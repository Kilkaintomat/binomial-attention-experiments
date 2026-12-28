from pathlib import Path
import sys,os,math,statistics as st,datetime as dt,json,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(Path.cwd()))
sys.path.insert(2,str(Path('prior').resolve()))
from common18 import read,put,save,table,append,digest
OUT=HERE/'results'
SEEDS=(11,22,33)
RS=(16,64,96)
def stamp():return dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).isoformat(timespec='seconds')
def task():
    d=Path(sys.argv[1])
    return d,read(d/'spec.json')
def report26(d,**kw):
    z=dict(at=stamp(),**kw);put(d/'progress.json',z);print(json.dumps(z,ensure_ascii=False),flush=True)
def finish26(d,**kw):
    put(d/'done.json',dict(at=stamp(),**kw))
def stats26(a):
    assert len(a)==3
    mu=st.mean(a);u=4.30265273*st.stdev(a)/math.sqrt(3)
    return dict(delta_pp=100*mu,low95=100*(mu-u),high95=100*(mu+u),per_seed_pp=[x*100 for x in a],success=mu>=.05 and mu>u)
