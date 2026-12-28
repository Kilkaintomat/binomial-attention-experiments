from base import *
import re
meta=read('wiki.json')
name='wikitext-103-raw-v1/train-00000-of-00002.parquet'
f=next(q for q in meta['siblings'] if q['rfilename']==name)
assert re.fullmatch('[a-f0-9]{40}',meta['sha'])
path=Path('wiki_train.parquet')
if not path.exists():
    subprocess.run(['curl','--retry','3','-fsSL','--max-time','1500','https://huggingface.co/datasets/Salesforce/wikitext/resolve/'+meta['sha']+'/'+name,'-o','wiki.tmp'],check=True)
    with open('wiki.tmp','rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==f['lfs']['sha256']
    Path('wiki.tmp').replace(path)
sys.path.insert(0,'arrow')
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from collections import Counter
import numpy as np
t=AutoTokenizer.from_pretrained('pretrained',local_files_only=True)
docs=[];ids=set();s=[]
for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['text']):
    for line in batch.column(0).to_pylist():
        if re.match('^= [^=].*[^=] =$' ,line.strip()):
            if s and len(''.join(s))>3000:
                h=hashlib.sha256(''.join(s).encode()).hexdigest()
                x=t.encode(''.join(s),add_special_tokens=False)
                if len(x)>=1024 and h not in ids:docs.append(x[:1024]);ids.add(h)
            s=[]
            if len(docs)==200:break
        s.append(line)
    if len(docs)==200:break
x=np.asarray(docs);print(len(x));assert x.shape==(200,1024)
np.save('heldout.npy',x)
put('heldout.json',dict(name=name,source=meta['sha'],count=200,tokens=1024,sha=digest(x)))
