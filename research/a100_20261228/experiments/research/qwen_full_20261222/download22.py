from pathlib import Path
from types import SimpleNamespace
import json,re,subprocess,hashlib,traceback,os
from common18 import read,put
src=Path('large18.py').read_text()
exec(src[src.index('MODELS='):src.index('def load_large')])
for size in ('17b','4b'):
    try:
        path=fetch(size)
        rev=read(path/'manifest.json')['sha']
        files=list(path.glob('*.safetensors'))
        index=read(path/'model.safetensors.index.json',{})
        assert not set(index.get('weight_map',{}).values())-{f.name for f in files}
        print(size,rev,[(a.name,a.stat().st_size) for a in files],flush=True)
        put(path/'ready.json',dict(revision=rev,bytes=sum(a.stat().st_size for a in files)))
    except Exception:traceback.print_exc()
