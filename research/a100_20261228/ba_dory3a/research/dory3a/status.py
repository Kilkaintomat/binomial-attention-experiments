from pathlib import Path
import os,json
base=Path(__file__).resolve().parents[2]
links=base.parent/'ba_links27'
out=links/'results'
def rd(f):return json.loads(f.read_text()) if f.is_file() else {}
state=rd(links/'STATUS.json')
dory=rd(out/'03a_dory.json')
if state.get('stage')=='04_fractions' and not (out/'03a_dory.terminal.json').exists():
    state.update(stage='03a_dory',details=dory,progress=rd(base/'results/progress.json'))
print(json.dumps(dict(queue=rd(out/'QUEUE_3A.json'),worker=state,dory=dory,
                      stage17=rd(out/'17_dory.json')),ensure_ascii=False,indent=2))
