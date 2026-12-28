from pathlib import Path
import csv, json, os, time, hashlib, random
STAMP='20261218'
ROOT=Path('results')
def directory(stage):
    d=ROOT/(STAMP+'_'+str(stage));d.mkdir(exist_ok=True,parents=True);return d
def read(p,default=None):
    p=Path(p)
    return json.loads(p.read_text()) if p.is_file() else default
def put(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def table(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    t.replace(p)
def save(p,obj):
    import torch
    p=Path(p);t=p.with_suffix('.partial')
    torch.save(obj,t);t.replace(p)
def report(dest,**info):
    put(dest/'progress.json',info);print(json.dumps(info,ensure_ascii=False)[:450],flush=True)
def digest(*values):
    h=hashlib.sha256()
    for v in values:h.update(v.tobytes() if hasattr(v,'tobytes') else bytes(v))
    return h.hexdigest()
def append(p,line):
    with open(p,'a') as f:f.write(line.rstrip()+'\n')
def output():
    d=Path(os.environ['JOB_DIR']);d.mkdir(parents=True,exist_ok=True);return d
def state():
    return json.loads(os.environ['JOB_SPEC'])
def paramspec(cfg,seed):
    import torch
    torch.manual_seed(seed); random.seed(seed)
    torch.set_num_threads(2)
    assert 'A100' in torch.cuda.get_device_name()
    print('GPU',torch.cuda.get_device_name(),torch.__version__,cfg,flush=True)
