from pathlib import Path
import json
def read(p):return json.loads(Path(p).read_text())
for name in ['A','B','runs/extra']:
    spec=Path(name+'.json')
    if not spec.exists():continue
    jobs=read(spec)
    done=0
    for j in jobs:
        path=Path('runs')/j['name']
        if (path/'done.json').is_file():done+=1
        elif (path/'progress.json').is_file():
            d=read(path/'progress.json')
            print(j['name'],d['step'],'/',d['steps'],'batch loss',round(d['loss'],5),'training s',round(d['seconds']))
    print(name,done,'/',len(jobs),'completed')
for p in sorted(Path('runs/transfer').glob('*')):
    if p.is_file():print(p.name)
    elif (p/'progress.json').exists():
        d=read(p/'progress.json')
        print(p.name,d['step'],'/',d['steps'])
for name in ['A','B','CD','unit','smoke','adapters']:
    path=Path(name+'.exit')
    if path.exists():print(name,'exit',path.read_text().strip())
