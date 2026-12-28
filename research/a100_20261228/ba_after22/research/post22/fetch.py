from base import *
src=Path('prior/large18.py').read_text()
import re
exec(src[src.index('MODELS='):src.index('def load_large')])
MODELS['17b']='Qwen/Qwen3-1.7B-Base'
p=fetch('17b')
meta=read(p/'manifest.json')
assert meta['id']==MODELS['17b']
put(p/'ready.json',dict(name=meta['id'],sha=meta['sha']))
print(read(p/'ready.json'))
