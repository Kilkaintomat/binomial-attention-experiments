"""Materialize disjoint document prefixes on CPU; never consult a closed test split."""
import sys,os,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path('arrow').resolve()))
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common18 import digest
def run():
    p=Path(os.environ['LINKS'])/'corpus'
    t=AutoTokenizer.from_pretrained('pretrained',local_files_only=True)
    wiki=np.load('heldout.npy')
    assert wiki.shape==(200,1024) and digest(wiki)==json.load(open('heldout.json'))['sha']
    def ident(x):return hashlib.sha256(np.asarray(x,dtype='<i4').tobytes()).hexdigest()
    seen=set(map(ident,wiki));records=[];ids=[]
    for batch in pq.ParquetFile(p/'shard.parquet').iter_batches(batch_size=512,columns=['text']):
        for s in batch.column(0).to_pylist():
            if not s or len(s)<3400:continue
            tok=t.encode(s[:12000],add_special_tokens=False)[:1024]
            if len(tok)<1024 or ident(tok) in seen:continue
            seen.add(ident(tok));records.append(tok);ids.append(ident(tok))
            if len(ids)==1400:break
        if len(ids)==1400:break
    assert len(set(ids))==1400
    data=np.asarray(records,np.int32)
    np.save(p/'fine_eval.npy',data[:200]);np.save(p/'fine_train.npy',data[200:])
    info=dict(revision='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',source='HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet',wiki=digest(wiki),
              fine_eval=digest(data[:200]),fine_train=digest(data[200:]),heldout=200,train=1200,tokens=1024,overlap=0)
    (p/'docs.json').write_text(json.dumps(info,indent=2));print(info)
if __name__=='__main__':run()
