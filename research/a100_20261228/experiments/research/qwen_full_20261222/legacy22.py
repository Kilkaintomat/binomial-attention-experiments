"""Validation only. Fixed answer sets obtained exclusively from training labels."""
from common18 import *
import sys,statistics,collections,math,torch
base=Path('../graph_complexity').resolve()
orig=Path('../vt_depth_20261214').resolve()
sys.path.insert(0,str(base))
from train import Tokens,model_for
from engine import load,restore
from plan import spec
def records(p):
    with p.open() as f:
        for s in f:yield json.loads(s)
def enumerate_old():
    return sorted(list((orig/'runs').glob('*/checkpoint_last.pt'))+list((base/'runs').glob('*/checkpoint_last.pt')))
def setup(f):
    run=f.parent;name=run.name
    if run.parent.parent==orig:
        task='vt'
        meth=name.split('_')[-1]
        m,tok=load(spec('scratch','vt',meth,11))
        folder=orig/'data/vt'
        tr='train_1to'+name[5]+'.jsonl'
    else:
        job=read(run/'config.json')['job'];task=job['task']
        folder=base/'datasets'/task;tr='train.jsonl'
        tok=Tokens(folder/'vocab.json')
        m=model_for(job,tok)
    ck=restore(f,m)
    m.eval()
    opts=sorted(set(tuple(tok.encode(r['answer'])) for r in records(folder/tr)))
    assert all(opts)
    val=[([1]+tok.encode(r['prompt']),tuple(tok.encode(r['answer'])),r.get('hops',r.get('meta',{}).get('depth',0))) for r in records(folder/'validation.jsonl')]
    return m,opts,val,task,ck['step']
@torch.no_grad()
def score(m,opts,val):
    mods=[l.self_attn for l in m.model.layers if hasattr(l.self_attn,'lt_capture')]
    assert mods
    def batch(xx,mode=False,full=False):
        for mod in mods:mod.lt_capture=mode
        lens=torch.tensor(list(map(len,xx)),device='cuda')
        x=torch.nn.utils.rnn.pad_sequence([torch.tensor(v,device='cuda') for v in xx],batch_first=True)
        idx=torch.arange(len(x),device='cuda');mask=torch.arange(x.shape[1],device='cuda')[None,:]<lens[:,None]
        h=m.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        if mode:
            sink=torch.stack([mod.lt_attention[torch.arange(len(x)),:,lens.cpu()-1,0].mean(1) for mod in mods]).mean(0).tolist()
            for mod in mods:del mod.lt_attention;mod.lt_capture=False
        else:sink=None
        return torch.log_softmax(m.lm_head(h if full else h[idx,lens-1]).float(),-1),sink
    singles=all(len(o)==1 for o in opts)
    output=[]
    for i in range(0,len(val),4):
        pack=val[i:i+4];p=[r[0] for r in pack]
        z,sink=batch(p,True)
        gold=[x+list(a) for x,a,_ in pack]
        logits,_=batch(gold,False,True)
        for j,(x,a,depth) in enumerate(pack):
            first=z[j];eos=float(first[2].exp());empty=int(first.argmax()==2)
            greedy=tuple(logits[j,len(x)-1:len(x)+len(a)].argmax(-1).tolist())==a+(2,)
            if singles:chosen=opts[int(first[[o[0] for o in opts]].argmax())]
            else:
                # Exact constrained ranking of full answer strings, including EOS.
                scores=[]
                for k in range(0,len(opts),16):
                    sub=opts[k:k+16]
                    probs,_=batch([x+list(o) for o in sub],False,True)
                    ix=[(b,len(x)-1+t,c) for b,o in enumerate(sub) for t,c in enumerate(o+(2,))]
                    b,t,c=zip(*ix);scores.extend(torch.zeros(len(sub),device='cuda').scatter_add_(0,torch.tensor(b,device='cuda'),probs[list(b),list(t),list(c)]).tolist())
                chosen=opts[max(range(len(scores)),key=scores.__getitem__)]
            output.append(dict(depth=str(depth),covered=int(a in opts),eos_probability=eos,empty=empty,greedy_exact=int(greedy),forced=int(chosen==a),rescued=empty*int(chosen==a),sink=sink[j]))
    return output
def run(dest,tiny=False):
    import traceback
    out=[];failed=[]
    dest.mkdir(exist_ok=True,parents=True)
    files=enumerate_old()
    if tiny:files=[next(f for f in files if f.parent.name==s) for s in ('depth8_baseline','main_vt_dag_binomial_s11','main_metaqa_baseline_s11')]
    for f in files:
        name=f.parent.name
        try:
            cached=dest/(name+'.json')
            if not cached.exists():
                m,opts,val,task,step=setup(f)
                r=score(m,opts,val[:1] if tiny else val)
                del m
                stats=[]
                for dep in sorted(set([a['depth'] for a in r]+['all'])):
                    g=[a for a in r if dep=='all' or a['depth']==dep]
                    covered=[v for v in g if v['covered']]
                    first_end=[v for v in g if v['empty']]
                    separate=dict(covered_n=len(covered),forced_given_covered=statistics.mean(v['forced'] for v in covered) if covered else None,empty_n=len(first_end),forced_given_empty=statistics.mean(v['forced'] for v in first_end) if first_end else None)
                    stats.append(dict(**separate,run=name,task=task,step=step,options=len(opts),depth=dep,n=len(g),**{k:statistics.mean(v[k] for v in g) for k in r[0] if k!='depth'}))
                put(cached,stats)
            out+=read(cached);table(dest/'rescored.csv',out)
            print(name,len(out),flush=True)
        except Exception:
            traceback.print_exc();failed.append(name)
        torch.cuda.empty_cache()
    if failed:raise RuntimeError(failed)
    put(dest/'done.json',dict(checkpoints=len(files),slices=len(out)))
if __name__=='__main__':run(output(),state().get('tiny',False))
