"""One-time CPU preparation from the two verified public releases."""
from pathlib import Path
import sys, csv, shutil
import numpy as np
from maze_transfer.data import DATA, new_rows, persist
from maze_transfer.restore import read,save,sha,ROOT
from maze_transfer.evaluate import checkpoint
A=Path('assets')
seeds=(11,23,37,53,71)
def prepare(rel):
    A.mkdir(exist_ok=True)
    manifest=read(rel/'ARTIFACT_MANIFEST.json')['files']
    def cp(src,dest):
        key=src.relative_to(rel).as_posix()
        assert sha(src)==manifest[key]['sha256'], key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    src=rel/'code/graphs/src/transport_reasoning/reachability'
    for k in ('__init__','config','model','data','metrics','training'):
        cp(src/(k+'.py'),Path('loop27/er')/(k+'.py'))
    g=rel/'data/graphs'
    for sub in ('er/train','er/validation','er/test_far','.'):
        for p in (g/sub).rglob('*') if sub!='.' else [g/'manifest.json']:
            if p.is_file():cp(p,A/'graphs'/p.relative_to(g))
    info=[]
    index=list(csv.DictReader(open('results/artifacts_20261129/RUN_INDEX.csv')))
    for seed in seeds:
        for model in ('R16-one','F4-bin'):
            r,=[r for r in index if r['task']=='er' and r['method']==model and int(r['seed'])==seed]
            cp(rel/r['best_checkpoint'],A/f'{model}_{seed}.pt')
        for m in ['R64-one','F4-graph','MAGNA-graph']:
            p,state,prov,c=checkpoint(m,seed)
            info.append(dict(method=m,seed=seed,sha256=prov['checkpoint_sha256'],step=state['step']))
            if m=='MAGNA-graph': continue
            d,=[rel/r['directory'] for r in index if r['task']=='maze' and int(r['seed'])==seed
                and manifest[r['best_checkpoint']]['sha256']==prov['checkpoint_sha256']]
            cp(d/'metrics.jsonl', A/f'{m}_{seed}.jsonl')
    save(A/'origin_weights.json',info)
    for s in (12,16):
        excluded=set();prior={}
        for d in (DATA,ROOT/'validation_fixes_20261130/data'):
            for meta in sorted(d.glob('*.json')):
                if read(meta)['size']!=s:continue
                data=meta.with_suffix('.npz')
                assert sha(data)==read(meta)['sha256']
                ids=set(np.load(data)['ids'].tolist())
                excluded.update(ids);prior[meta.stem]=len(ids)
        used=set(excluded);rows=[];i=0
        while len(rows)<1000:
            for row in new_rows((s,'dfs',2026122700+s,i,min(250,1000-len(rows)),False)):
                if row[0] not in used:rows.append(row);used.add(row[0])
            i+=1
        persist(f'confirm{s}',rows,s,'dfs',2026122700+s,'confirmation',A)
        z=set(np.load(A/f'confirm{s}.npz')['ids'].tolist())
        assert len(z)==1000 and not z & excluded
        audit=dict(size=s,excluded=len(excluded),sources=prior,overlap=len(excluded&z),n=len(z))
        save(A/f'd4_{s}.json',audit);print(audit,flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
