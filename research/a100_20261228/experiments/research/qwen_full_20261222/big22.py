from mech22 import *
from vt22 import VT
from transformers import AutoTokenizer
from transfer import Adapter
import re, json,subprocess
MODELS={'2b':'Qwen/Qwen3.5-2B','17b':'Qwen/Qwen3-1.7B','4b':'Qwen/Qwen3.5-4B-Base'}
def fetch(size):
    if size!='2b' and (Path('weights')/size/'ready.json').exists():return Path('weights')/size
    if size=='2b':return Path('pretrained')
    path=Path('weights')/size
    path.mkdir(exist_ok=True,parents=True)
    name=MODELS[size]
    def get(url,dst):
        if dst.is_file():return
        tmp=dst.with_suffix(dst.suffix+'.part')
        subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','20','--max-time','1800','-o',str(tmp),url],check=True)
        tmp.replace(dst)
    get('https://huggingface.co/api/models/'+name+'?blobs=true',path/'manifest.json')
    manifest=read(path/'manifest.json');rev=manifest['sha'];assert re.fullmatch('[a-f0-9]{40}',rev)
    for row in manifest['siblings']:
        f=row['rfilename']
        if not (re.fullmatch(r'model[-.0-9a-z]+\.safetensors',f) or f in ('model.safetensors','config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json')):continue
        get('https://huggingface.co/'+name+'/resolve/'+rev+'/'+f,path/f)
        if 'lfs' in row:
            with open(path/f,'rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==row['lfs']['sha256']
    assert list(path.glob('*.safetensors'))
    return path

def load_large(size,path):
    if size=='2b':return transfer.load()
    if size=='17b':
        from transformers.models.qwen3 import modeling_qwen3 as q3
        q3.eager_attention_forward=wrap(q3.eager_attention_forward)
        cls=q3.Qwen3ForCausalLM
    else:cls=hf.Qwen3_5ForCausalLM
    m,info=cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
    for k in ('missing_keys','mismatched_keys','error_msgs'):assert not info.get(k),k
    return m.requires_grad_(False).eval().cuda()
def adapters(m,size):
    for layer in m.model.layers:
        attn=getattr(layer,'self_attn',None)
        if attn is not None:
            for name in ('q_proj','k_proj','v_proj','o_proj'):
                setattr(attn,name,Adapter(getattr(attn,name),attn.head_dim if name=='q_proj' and size!='17b' else None))
        else:
            g=layer.linear_attn
            for name in ('in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj'):
                setattr(g,name,Adapter(getattr(g,name)))
    return {n:p for n,p in m.named_parameters() if p.requires_grad}
def demonstration(data):
    parts=[]
    for j in range(4):
        x,y,q,_=data.row(7500000+j,1+j,False)
        facts=[x[k:k+4] for k in range(len(data.start),len(data.start)+528,4)]
        ids={r[0]:r for r in facts}
        z=x[q];chain=[]
        while z in ids:
            chain.append(ids[z]);z=ids[z][2]
        parts+=data.start+[t for f in reversed(chain) for t in f]+x[len(data.start)+528:]+[data.options[y]]+data.enc('\n')
    return parts
@torch.no_grad()
def perplexity(m,path):
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    rows=Path('../graph_complexity/datasets/clutrr/validation.jsonl').read_text().splitlines()
    text='\n'.join(json.loads(r)['prompt'].split('Question')[0] for r in rows)
    ids=tokenizer.encode(text,add_special_tokens=False)[:4097];assert len(ids)>1024
    x=torch.tensor([ids],device='cuda')
    losses=[]
    m.eval();C.watch=None
    for i in range(0,len(ids)-1,512):
        y=x[:,i+1:i+513]
        h=m.model(input_ids=x[:,i:i+y.size(1)],use_cache=False).last_hidden_state
        for j in range(0,y.size(1),32):
            logits=m.lm_head(h[0,j:j+32]).float()
            losses.append(F.cross_entropy(logits,y[0,j:j+32],reduction='sum').item())
    return dict(ppl=math.exp(sum(losses)/(len(ids)-1)),tokens=len(ids)-1,hash=digest(np.array(ids)))
def select_heads(rows):
    selected={}
    for row in rows:
        if row['s']>=.5:selected.setdefault(row['layer'],[]).append(row['head'])
    return selected
@torch.no_grad()
def sample_heads(m,data,dest,tag):
    w={};m.eval();C.watch=w
    for d in range(1,9):
        a=dataset(data,d)
        for j in range(0,32,8):
            init_watch(a['q'],torch.tensor(a['src'][j:j+8],device='cuda'),None)
            transfer.scores(m,data,torch.tensor(a['x'][j:j+8],device='cuda'))
    C.watch=None
    table(dest/('probe_'+tag+'.csv'),heads_info(w,256,tag))
def sweep(m,data,dest,heads,bs):
    grid=[]
    for a in (0.,.1,.25,.5,1.):
        C.heads=heads;C.alpha=a
        vals,_=evaluate(m,data,dest,'alpha_'+str(a),bs=bs,reference=False)
        for d in vals:grid.append(dict(alpha=a,depth=d,accuracy=vals[d]))
    table(dest/'alpha_grid.csv',grid)
    cand=[row for row in grid if row['depth']==12]
    return dict(best=max(cand,key=lambda r:r['accuracy'])['alpha'],best_positive=max(cand[1:],key=lambda r:r['accuracy'])['alpha'])
def top(rows):
    a=max(rows,key=lambda z:z['s'])
    return {a['layer']:[a['head']]}
def diagnostic(m,data,cfg,dest,bs):
    mode=cfg['mode']
    if mode=='pilot':
        params,_=transfer.attach(m,SELECT,'vanilla');restore(params,PILOT/'adapter.pt')
    elif mode!='frozen':
        params=adapters(m,'2b');restore(params,Path(cfg['parent'])/'adapter.pt')
    choices=[];C.heads={int(k):v for k,v in cfg['heads'].items()}
    if mode in ('pilot','frozen','oracle'):
        choices=[(True,True,'native',64,1.)]
        if mode=='oracle':choices.insert(0,(True,False,'native',64,1.))
        if mode=='frozen':choices.extend([(False,False,'native',4,.25)])
    elif mode=='r':
        choices=[(False,False,'native',r,cfg['alpha']) for r in (1,2,4,8,16,32,64)]
    elif mode=='robust':
        choices=[(False,False,op,cfg['r'],cfg['alpha']) for op in ('no_sink','top1','top4','top16','temp')]
    elif mode=='random':
        choices=[(False,False,'native',4,.25)]
    assert choices
    grid=[]
    for active,causal,op,r,alpha in choices:
        C.active=active;C.causal_oracle=causal;C.op=op;C.r=r;C.alpha=alpha
        name=('causal_' if causal else '')+op+'_'+str(r)
        vals,_=evaluate(m,data,dest,name,bs=bs)
        for d,v in vals.items():grid.append(dict(mode=mode,oracle=active,causal=causal,op=op,r=r,alpha=alpha,depth=d,accuracy=v))
        table(dest/'curve.csv',grid)
    best=max([z for z in grid if z['depth']==12],key=lambda z:z['accuracy'])
    put(dest/'done.json',dict(r=best['r'],val_ood=best['accuracy'],rows=len(grid)))
def large(cfg,dest):
    size=cfg['size'];kind=cfg['kind'];seed=cfg['seed'];bs=cfg['bs']
    path=fetch(size);data=VT(path)
    m=load_large(size,path);paramspec(cfg,seed);C.active=False;C.watch=None;C.heads={};C.alpha=0.;C.r=4
    if kind=='diagnostic':
        diagnostic(m,data,cfg,dest,bs);return
    if size=='17b':
        ref=VT('pretrained')
        for dep in [1,8,12,16,32]:
            z=dataset(data,dep);orig=dataset(ref,dep)
            for key in ['src','y','p','q']:assert np.array_equal(z[key],orig[key])
        put(dest/'alignment.json',dict(n=544,nonce='graph-and-target-aligned',depths=[1,8,12,16,32]))
    if kind=='few':
        vals,rows=evaluate(m,data,dest,'fewshot4',bs=bs,prefix=demonstration(data),reference=size=='2b')
        put(dest/'done.json',dict(val_id=float(np.mean([vals[d] for d in range(1,9)])),by_depth=vals));return
    if kind=='frozen':
        vals,rows=evaluate(m,data,dest,'frozen',bs=bs,reference=False)
        selected=select_heads(rows)
        chosen=selected or top(rows)
        best=sweep(m,data,dest,chosen,bs)
        put(dest/'choice.json',dict(eligible=bool(selected),heads=chosen))
        put(dest/'done.json',dict(candidates=selected,sbar=max(a['s'] for a in rows),by_depth=vals,best=best));return
    params=adapters(m,size)
    if cfg.get('parent'):restore(params,Path(cfg['parent'])/'adapter.pt')
    heads={int(i):h for i,h in cfg.get('heads',{}).items()}
    if kind=='sweep':
        best=sweep(m,data,dest,heads,bs)
        put(dest/'done.json',dict(**best,candidates=heads));return
    if kind not in ('base','A0','A0q','A0vo','D0'):
        C.heads=heads;C.alpha=cfg['alpha'];C.op='scale' if kind in ('scale-zero','D-scale') else 'native'
    if cfg.get('from_scratch'):
        for name,p in params.items():p.requires_grad_(any(f'.layers.{i}.self_attn.' in name for i in heads))
    if kind in ('A1','A0vo') or (kind=='all' and cfg.get('allheads_control')=='A1'):
        for name,p in params.items():p.requires_grad_(any(f'.layers.{i}.self_attn.{pr}_proj.' in name for i in heads for pr in ('v','o')))
    if kind in ('A2','A2-learn','A0q','A2-zero','scale-zero') or (kind=='all' and cfg.get('allheads_control')!='A1'):
        for name,p in params.items():p.requires_grad_('.self_attn.' in name)
    initial=digest(*(p.detach().cpu().numpy() for p in params.values()))
    trainable=[p for p in params.values() if p.requires_grad];assert trainable
    optgroups=[dict(params=trainable,lr=1e-4)]
    if kind in ('A2-learn','A2-zero','scale-zero','D-transfer','D-scale'):
        C.alpha=torch.nn.Parameter(torch.tensor(.1 if kind=='A2-learn' else 0.,device='cuda'))
        optgroups.append(dict(params=[C.alpha],lr=.01,weight_decay=0.));trainable.append(C.alpha)
    opt=torch.optim.AdamW(optgroups,lr=.0001,weight_decay=.01)
    def alpha():return float(C.alpha.detach()) if torch.is_tensor(C.alpha) else C.alpha
    ck=dest/'resume.pt';steps=cfg['steps'];trace=[];elapsed=0.;start=0;stream='0'*64
    defs=read(dest/'before.json')
    if not defs:
        if kind in ('A2-zero','scale-zero','A0q','A0vo','A0','D0','D-transfer','D-scale'):
            with torch.no_grad():
                fixed=torch.as_tensor(dataset(data,1)['x'][:2],device='cuda')
                h=C.heads;C.heads={};vanilla=transfer.scores(m,data,fixed)
                C.heads=h;pred=transfer.scores(m,data,fixed)
                assert torch.equal(vanilla,pred)
                put(dest/'identity.json',dict(exact=True))
        sample_heads(m,data,dest,'before')
        current=C.heads;C.heads={}
        defs=perplexity(m,path)
        C.heads=current
        put(dest/'before.json',defs)
    if ck.exists():
        a=torch.load(ck,map_location='cpu',weights_only=True);trace=a['trace'];start=a['step'];stream=a['stream'];elapsed=a['elapsed']
        with torch.no_grad():
            for n,p in params.items():p.copy_(a['params'][n])
            if kind in ('A2-learn','A2-zero','scale-zero','D-transfer','D-scale'):C.alpha.fill_(a['alpha'])
        opt.load_state_dict(a['opt'])
    m.train()
    tick=time.monotonic();micro=cfg.get('micro',2) if int(os.environ.get('JOB_ATTEMPT','1'))==1 else 1
    for i in range(start,steps):
        cap=(1,2,4,8)[min(3,i*4//steps)] if kind=='base' or cfg.get('from_scratch') else 8
        rng=random.Random(3011700000+seed*100000+i)
        # Shared input hash across accumulation sizes; alternating order for every row.
        rows=[data.row(40000000+seed*100000+int(kind!='base')*10000000+i*8+k,rng.randint(1,cap),bool(k%2)) for k in range(8)]
        x=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows])
        stream=digest(bytes.fromhex(stream),x,y)
        for j,group in enumerate(opt.param_groups):group['lr']=schedule(i+1,steps)*(1.e-4 if j==0 else .01)
        opt.zero_grad(set_to_none=True);loss=0.
        for b in range(0,8,micro):
            X=torch.as_tensor(x[b:b+micro],device='cuda');Y=torch.as_tensor(y[b:b+micro],device='cuda')
            z=F.cross_entropy(transfer.scores(m,data,X),Y)*micro/8.
            z.backward();loss+=z.item()
        torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step()
        j=i+1
        if j==1 or j%10==0 or j==steps:
            t=elapsed+time.monotonic()-tick
            trace.append(dict(step=j,loss=loss,alpha=alpha(),lr=opt.param_groups[0]['lr'],seconds=t))
            table(dest/'trace.csv',trace);report(dest,**trace[-1])
            if j==50:put(dest/'speed.json',dict(seconds=t,projected=t*steps/50))
        if j%250==0 or j==steps:
            save(ck,dict(step=j,elapsed=elapsed+time.monotonic()-tick,trace=trace,stream=stream,alpha=alpha(),params={k:v.detach().cpu() for k,v in params.items()},opt=opt.state_dict()))
    save(dest/'adapter.pt',{k:v.detach().cpu() for k,v in params.items()})
    train_s=elapsed+time.monotonic()-tick
    scores,rows=evaluate(m,data,dest,'after',bs=bs,reference=size=='2b')
    selected=select_heads(rows);s=max(a['s'] for a in rows)
    if defs is not None:
        after=perplexity(m,path);assert defs['hash']==after['hash']
        table(dest/'perplexity.csv',[dict(when='before',**defs),dict(when='after',**after)])
    val=float(np.mean([scores[d] for d in range(1,9)]))
    put(dest/'done.json',dict(val_id=val,passed=bool(val>=.9),val_ood=scores[12],alpha=alpha(),by_depth=scores,
        candidates=selected,sbar=s,s16=s**16,s32=s**32,stream=stream,init=initial,steps=steps,seconds=train_s,parameters=sum(p.numel() for p in trainable)))
if __name__=='__main__':large(state(),output())
