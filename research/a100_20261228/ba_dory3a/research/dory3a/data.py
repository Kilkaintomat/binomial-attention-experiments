"""CPU-only preparation. No Dory predictions are used in selection."""
import itertools, json, os, random, re, hashlib, string
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq

D = Path('data')
tok = Tokenizer.from_file('model/tokenizer.json')
def enc(s):
    return tok.encode(s, add_special_tokens=False).ids
def sha(x):
    return hashlib.sha256(x).hexdigest()

def corpus():
    source = Path('../ba_links27/corpus/shard.parquet')
    groups = {'diag': (256, 1024), 'bpb1024': (500, 1024), 'bpb4096': (100, 4096)}
    sets = {k: [] for k in groups}
    seen = set()
    for block in pq.ParquetFile(source).iter_batches(batch_size=256, columns=['text'],use_threads=False):
        for text in block.column(0).to_pylist():
            if not text or len(text)<2000: continue
            if len(sets['bpb1024'])>=500 and len(text)<7200:continue
            if sha(text.encode()) in seen:continue
            ids = enc(text[:31000])
            if len(ids)<1024:continue
            key = next((k for k,(n,s) in groups.items() if len(ids)>=s and len(sets[k])<n),None)
            if not key: continue
            prefix = sha(np.asarray(ids[:1024], dtype='<i4').tobytes())
            if prefix in seen:continue
            seen.update((prefix,sha(text.encode())))
            sets[key].append(ids[:groups[key][1]])
        if all(len(sets[k])==n for k,(n,s) in groups.items()):break
    for k,(n,t) in groups.items():
        a = np.array(sets[k], dtype=np.int32)
        assert a.shape == (n,t), (k,a.shape)
        # One BOS context token before the first scored token would lengthen the forward.
        # Score positions 2..T given 1..T-1, count precisely the corresponding bytes.
        sizes = np.array([len(tok.decode(x[1:].tolist(),skip_special_tokens=False).encode()) for x in a])
        assert min(sizes)>0
        np.savez(D/(k+'.npz'),ids=a, sizes=sizes)
        print(k,a.shape,sha(a.tobytes()),flush=True)

def questions():
    def clean(s):
        return re.sub(r'\[.*?\]', '',s.strip().replace(' [title]', '. ')).replace('  ',' ').strip()
    for name in ('hellaswag','ARC-Easy','ARC-Challenge','piqa','lambada'):
        if name == 'lambada':
            pool = [json.loads(x) for x in (D/'lambada.jsonl').read_text().splitlines() if x.strip()]
        else:
            pool = pq.read_table(D/(name+'.parquet'),use_threads=False).to_pylist()
        random.Random(271203).shuffle(pool)
        rows = []
        for x in pool:
            if name == 'hellaswag':
                prompt = clean(x['activity_label']+': '+x['ctx_a']+' '+x['ctx_b'].capitalize())
                ends = [clean(w) for w in x['endings']]
                label = int(x['label'])
            elif name.startswith('ARC'):
                prompt='Question: '+x['question'].strip()+'\nAnswer:'
                ends = x['choices']['text']
                label=x['choices']['label'].index(x['answerKey'])
            elif name == 'piqa':
                prompt='Question: '+x['goal'].strip()+'\nAnswer:'
                ends=[x['sol1'],x['sol2']]
                label=int(x['label'])
            else:
                prompt, target = x['text'].rstrip().rsplit(' ',1)
                ends=[target]; label=0
            ctx=[1]+enc(prompt)
            opts=[enc(' '+w.strip()) for w in ends]
            assert min(map(len,opts))>0 and 0<=label<len(opts)
            rows.append([ctx,opts,label])
            if len(rows)==1000:break
        assert len(rows)==1000
        print(name,len(rows),max(len(c)+max(map(len,o)) for c,o,l in rows),flush=True)
        (D/(name+'.json')).write_text(json.dumps(rows,separators=(',',':')))

def vt():
    colors=['red','blue','green','yellow']
    choices=[enc(' '+c) for c in colors]
    assert all(len(v)==1 for v in choices)
    pool=[x for n in (1,2,3) for y in itertools.product(string.ascii_uppercase,repeat=n)
          if (x:=''.join(y)) and len(enc(' '+x))==1 and enc(' '+x+' copies')[0]==enc(' '+x)[0]]
    assert len(pool)>80
    def problem(rng,d,ans,example):
        names = iter(rng.sample(pool,68))
        facts=[]; query=''
        # Keep the number of facts fixed, including for the short demonstration questions.
        chains=[[next(names) for _ in range(17)] for _ in range(4)]
        order=rng.sample(range(4),4)
        limit=8 if example else 16
        for j in range(limit+1):
            for i in rng.sample(order,len(order)):
                a=chains[i]
                facts.append(' '+a[j]+(' = '+colors[i] if j==0 else ' copies '+a[j-1])+';')
        txt='Facts:'+''.join(facts)+'\nColor of '+chains[ans][d]+'? Answer:'
        return txt+(' '+colors[ans]+'\n' if example else '')
    rng=random.Random(3017)
    prompt='Track copies in order. Answer with exactly one color: red, blue, green or yellow.\n'
    for i in range(8):prompt+=problem(rng,i+1,i%4,True)
    base=[1]+enc(prompt)
    sets={}
    for part,depths,count in [('probe',[4,8],128),('vt',[1,2,4,8,16],128)]:
        for d in depths:
            rows=[]; answers=list(range(4))*(count//4);rng.shuffle(answers)
            for i,answer in enumerate(answers):
                ids=([1] if part=='probe' else base)+enc(problem(rng,d,answer,False))
                rows.append([ids,answer])
            sets[part+str(d)]=rows
            print(part,d,len(rows),min(len(x) for x,l in rows),max(len(x) for x,l in rows))
    (D/'vt.json').write_text(json.dumps(dict(colors=choices,sets=sets),separators=(',',':')))

if __name__=='__main__':
    questions()
    vt()
    corpus()
    paths=sorted(list(D.glob('*.npz'))+list(D.glob('*.json')))
    (D/'prepared.sha256').write_text(''.join(f'{sha(f.read_bytes())}  {f}\n' for f in paths))
