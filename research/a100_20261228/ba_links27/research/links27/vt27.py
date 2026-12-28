"""Paired VT on validation only. The evaluator attaches labels after inference."""
from pathlib import Path
import math,os,sys,random,time,statistics as st,csv,functools,gc
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from common18 import read,put,table,digest,save
from core import load,X,transfer,polynomial
from train import schedule
from vt26 import src26,heads,PAIR
HERE=Path(os.environ['LINKS']);ROOT=HERE/'results';V=ROOT/'links'
OLD=Path('../post26/results')
SEEDS=(11,22,33);DEPTHS=(*range(1,9),16,24,32);POWERS=(0,16,32,64,96)
PHRASES=['copies','takes','gets value from','<-','is a copy of','копирует']
def clear():
    X.custom=None;X.pre=None;X.track=False;X.heads=heads(PAIR)
    X.obs={};X.losses=[];X.targets=None;X.mode='all';X.gates=None;X.record=False;X.alpha=0.;X.r=1
def check_start(params,s):
    init=digest(*(p.detach().cpu().numpy() for p in params.values()))
    assert init==read(OLD/f'4_link_move_{s}'/'done.json')['init']
    spec=read(OLD/f'4_link_move_{s}'/'spec.json')
    assert spec['lam']==1. and spec['steps']==500
    assert any(16 in p.shape for p in params.values())
    return init
def template(data,row,q,short=False,phrase=0):
    # Re-root every ninth copy, preserving all 132 facts, order, queries and labels.
    facts=np.asarray(row[len(data.start):len(data.start)+528]).reshape(132,4).tolist()
    parent={u:v for u,op,v,_ in facts if op==data.copy[0]}
    def level(u):
        j=0
        while u in parent:
            u=parent[u];j+=1
            if j>32:raise ValueError('cycle')
        return j
    if short:
        extra=list(data.options)*3
        random.Random(sum((j+1)*u for j,u in enumerate(sorted(parent)))).shuffle(extra)
        for i,(u,op,v,end) in enumerate(facts):
            if level(u) in (9,18,27):facts[i]=[u,data.assign[0],extra.pop(),end]
        parent={u:v for u,op,v,_ in facts if op==data.copy[0]}
    words=data.enc(' '+PHRASES[phrase]) if phrase else data.copy
    x=list(data.start);pos={};dep={}
    for u,op,v,end in facts:
        x+=[u]+(words if op==data.copy[0] else data.assign)
        pos[u]=len(x);dep[u]=level(u)
        x+=[v,end]
    x+=data.query;question=len(x);x+=row[q:]
    if phrase==0:
        assert len(row)==len(x) and question==q
        if not short:assert row==x
        else:assert not extra
    if short:assert max(dep.values())<=8
    return x,question,pos,dep,parent
def training_row(data,key,d,shuffle,short=False,phrase=0):
    raw,y,q,_=data.row(key,d,shuffle)
    x,q,pos,level,parent=template(data,raw,q,short,phrase)
    name=x[q];assert level[name]==d
    u=name
    while u in parent:u=parent[u]
    assert x[pos[u]]==data.options[y]
    # Only allowed label rows enter the training tensors.
    groups=[[(q,pos[name])],[(pos[u],pos[v]) for u,v in parent.items() if level[u]<=8],
            [(pos[u],pos[u]) for u in pos if u not in parent]]
    assert len(groups[1])==(116 if short else 32)
    return x,y,groups
def stream(data,s,i,arm,phrase=0):
    rng=random.Random(310000000+s*100000+i)
    domain=320000000 if not phrase else 930000000
    items=[training_row(data,domain+s*100000+i*8+k,rng.randint(1,8),bool(k%2),arm=='1b',phrase) for k in range(8)]
    x,y=map(np.asarray,zip(*[(a,b)for a,b,_ in items]))
    return x,y,[z[2] for z in items],rng.choice([16,32])
@functools.lru_cache(None)
def sparse_ids(s,arm):
    n={'2c':400,'2d':40}.get(arm,0)
    return set(random.Random(480011+s).sample(range(4000),400)[:n])
def use_label(arm,s,i):return arm in ('1a','1b','1c') or i in sparse_ids(s,arm)
def hook(i,out,a,v):
    h=X.heads[i][0];w=a[:,h];base=out[:,:,h]
    if X.record:X.obs[i]=w.detach()
    if X.targets is not None:
        for ids,u,t in X.targets:
            ok=t<=u
            prob=w[ids,u,t].float().clamp_min(1.e-30)
            X.losses.append(-prob.log().masked_fill(~ok,0.).sum()/ok.sum().clamp_min(1))
    if not X.alpha:return out
    z=polynomial(w,v[:,h],X.r,base)
    if X.mode=='gate':
        gain=X.gates[str(i)](X.hidden[i].float()).sigmoid()
        X.gains[i]=gain
    elif X.mode=='question':
        gain=torch.zeros_like(z[:,:,:1]);gain[:,-1]=1.
    else:gain=X.alpha
    y=out.clone();y[:,:,h]=(base.float()+gain*(z.float()-base.float())).to(out.dtype)
    return y
def training(arm,s,total=500,phrase=0,source=None):
    d=V/f'{arm}_{s}_{total}';d.mkdir(parents=True,exist_ok=True)
    if (d/'done.json').exists():return d
    clear();net,data,params=load('new',s,source or src26(s));net.train()
    init=check_start(params,s) if source is None else digest(*(p.detach().cpu().numpy() for p in params.values()))
    opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=.01)
    ck=d/'resume.pt';trace=[];start=0;sha='0'*64;labcount=0
    resume=ck if ck.exists() else V/f'{arm}_{s}_500/resume.pt' if total==2000 else None
    if resume:
        a=torch.load(resume,map_location='cpu',weights_only=False)
        with torch.no_grad():
            for n,p in params.items():p.copy_(a['params'][n])
        opt.load_state_dict(a['opt']);start,sha,trace,labcount=a['state']
    for i in range(start,total):
        x,y,groups,r=stream(data,s,i,arm,phrase)
        sha=digest(bytes.fromhex(sha),x,y)
        X.alpha=0. if arm in ('ctrl','1c') else 1. if arm=='2a' or phrase else min(i/100.,1.)
        X.r=r;X.custom=hook if arm!='ctrl' else None
        # Identical 500-step prefix, then resume both arms with the same continuation schedule.
        lr=schedule(i+1,500 if i<500 and total>=500 else total)*.0001
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);lm=reg=0.
        for b in range(0,8,2):
            rows=[j for j in range(2) if use_label(arm,s,i*8+b+j)]
            X.targets=None;X.losses=[];labcount+=len(rows)
            if rows:
                X.targets=[]
                for k in range(3):
                    pairs=torch.tensor([groups[b+j][k]for j in rows],device='cuda')
                    X.targets.append((torch.tensor(rows,device='cuda')[:,None],pairs[...,0],pairs[...,1]))
            tokens=torch.as_tensor(x[b:b+2],device='cuda')
            if i==0 and b==0 and X.alpha==0:
                cb=X.custom;X.custom=None
                with torch.random.fork_rng(devices=[tokens.device.index]):ref=transfer.scores(net,data,tokens).detach()
                X.custom=cb
            logits=transfer.scores(net,data,tokens)
            if i==0 and b==0 and X.alpha==0:assert torch.equal(logits.detach(),ref)
            ce=F.cross_entropy(logits,torch.as_tensor(y[b:b+2],device='cuda'))
            if rows:assert len(X.losses)==6
            penalty=torch.stack(X.losses).mean()*len(rows)/2 if rows else ce.new_zeros(())
            ((ce+penalty)/4).backward()
            lm+=ce.item()/4;reg+=penalty.item()/4
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
        if (i+1)%10==0 or i==0:
            trace.append(dict(step=i+1,lm=lm,link=reg,alpha=X.alpha,r=r,labelled=labcount,lr=lr))
            put(d/'progress.json',trace[-1]);table(d/'trace.csv',trace)
        if (i+1)%100==0 or i+1==total:save(ck,dict(state=(i+1,sha,trace,labcount),opt=opt.state_dict(),params={n:p.detach().cpu()for n,p in params.items()}))
    if total==500 and arm!='1b':assert sha==read(OLD/f'4_link_move_{s}/done.json')['stream']
    if arm in ('2c','2d'):assert labcount==len(sparse_ids(s,arm))
    save(d/'adapter.pt',{n:p.detach().cpu()for n,p in params.items()})
    put(d/'done.json',dict(arm=arm,seed=s,steps=total,stream=sha,init=init,labelled=labcount,phrase=phrase))
    clear();return d
def validate_rows(data,dep,shuffle,phrase=0,count=128):
    xs=[];ys=[];paths=[]
    for i in range(count):
        raw,answer,q,locs=data.row(870000000+dep*10000+2*i,dep,shuffle)
        row,q,pos,levels,parents=template(data,raw,q,False,phrase)
        for loc in locs:
            u=raw[loc-2];z=row.copy();z[q]=u
            path=[q,pos[u]]
            while u in parents:
                u=parents[u];path.append(pos[u])
            assert len(path)==dep+2
            xs.append(z);ys.append(data.options.index(z[path[-1]]));paths.append(path)
        assert sorted(ys[-4:])==[0,1,2,3]
    return np.array(xs),np.array(ys),np.array(paths)
def kgroup(k):return '1-8' if k<=8 else '9-16' if k<=16 else '17-32'
@torch.no_grad()
def measure(net,data,dep,sh,r,phrase=0,mode='all',count=128,prepared=None):
    x,y,paths=prepared if prepared is not None else validate_rows(data,dep,sh,phrase,count)
    X.custom=hook;X.record=True;X.targets=None;X.mode=mode;X.alpha=float(r!=0);X.r=max(1,r)
    scores=[];accum=defaultdict(list);gains=[]
    for j in range(0,len(x),8):
        tok=torch.as_tensor(x[j:j+8],device='cuda')
        X.obs={};pred=transfer.scores(net,data,tok);scores.append(pred.float().cpu().numpy())
        if mode=='gate':gains.extend([float(g[:,-1].mean())for g in X.gains.values()])
        path=torch.as_tensor(paths[j:j+8],device='cuda');u,t=path[:,:-1],path[:,1:]
        b=torch.arange(len(tok),device='cuda')[:,None]
        assert len(X.obs)==2
        for layer,w in X.obs.items():
            links=w[b,u].argmax(-1)==t
            mass=w[b,u,t].float()
            # Row of the positive-hop operator at the queried variable, without supplying any target to the model.
            z=torch.zeros(len(tok),1,w.size(-1),device='cuda');z.scatter_(2,path[:,:1,None],1.)
            maxw=w.float();value=z;stop=max(r,1)
            for _ in range(stop):value=.5*(value+value@maxw)
            color=((value-z*2.**(-stop))/(1-2.**(-stop))).squeeze(1).gather(1,path[:,-1:])
            accum[layer].append(torch.cat((links.float(),mass,links.all(1,keepdim=True).float(),color),1).cpu().numpy())
    sc=np.concatenate(scores);ok=sc.argmax(1)==y
    assert np.isfinite(sc).all()
    result=dict(depth=dep,order='shuffle' if sh else 'direct',r=r,accuracy=float(ok.mean()),all4=float(ok.reshape(-1,4).all(1).mean()),
                query_gate=float(np.mean(gains)) if gains else None,hash=digest(x,y))
    steps=[]
    for layer,a in accum.items():
        w=np.concatenate(a)
        result[f'route_L{layer}']=float(w[:,-2].mean());result[f'color_L{layer}']=float(w[:,-1].mean())
        for col in range(dep+1):
            k=dep if col==0 else dep-col+1
            steps.append(dict(depth=dep,order=result['order'],r=r,layer=layer,head=X.heads[layer][0],edge='R-q' if not col else 'R-c',k=k,band=kgroup(k),
                 hit=float(w[:,col].mean()),mass=float(w[:,dep+1+col].mean()),n=len(w)))
    X.record=False;X.obs={}
    return dict(result=result,steps=steps)
def evaluate(arm,s,steps,depths,phrase=0):
    d=V/f'{arm}_{s}_{steps}';clear()
    if all((d/f'v{dep}_{sh}_{r}.json').exists() for dep in depths for sh in (0,1) for r in POWERS):return
    net,data,_=load('new',s,d)
    for dep in depths:
        for sh in (0,1):
            prepared=validate_rows(data,dep,sh,phrase)
            for r in POWERS:
                f=d/f'v{dep}_{sh}_{r}.json'
                if not f.exists():put(f,measure(net,data,dep,sh,r,phrase,prepared=prepared))
        put(d/'eval.json',dict(depth=dep))
    clear()
def choose(arm,total):
    rows={}
    for r in POWERS[1:]:
        rows[r]=st.mean(read(V/f'{arm}_{s}_{total}/v12_0_{r}.json')['result']['accuracy']for s in SEEDS)
    m=max(rows,key=rows.get)
    f=V/f'{arm}_{total}_r.json';z=dict(r=m,d12=rows[m],scores={str(k):w for k,w in rows.items()})
    if f.exists():assert read(f)==z
    else:put(f,z)
    return m
def cohort(arms,total=500,phrase=0):
    for arm in arms:
        for s in SEEDS:
            source=V/f'1a_{s}_500' if phrase else None
            training(arm,s,total,phrase,source)
            print('trained',arm,s,total,flush=True)
    for s in SEEDS:
        z=[read(V/f'{a}_{s}_{total}/done.json') for a in arms]
        assert len({v['init'] for v in z})==1
        assert len({v['stream'] for v in z if v['arm']!='1b'})==1
    for a in arms:
        for s in SEEDS:evaluate(a,s,total,[12],phrase)
        choose(a,total)
    for a in arms:
        for s in SEEDS:evaluate(a,s,total,DEPTHS,phrase)
        print('evaluated',a,total,flush=True)
def experiment1():
    arms=['ctrl','1a','1b','1c']
    cohort(arms)
    scores={a:read(V/f'{a}_500_r.json')['d12']for a in arms[1:]}
    put(V/'gate_source.json',dict(arm=max(scores,key=scores.get),d12=scores))
def experiment2():
    cohort(['ctrl','2a','2b','2c','2d'])
    low=[]
    for a in ('2a','2b'):
        r=choose(a,500)
        val=st.mean(read(V/f'{a}_{s}_500/v{k}_0_{r}.json')['result']['accuracy']for s in SEEDS for k in range(1,9))
        if val<.9:low.append(a)
    put(V/'extend.json',dict(arms=low))
    if low:cohort(['ctrl']+low,2000)
def set_gates(net):
    net.requires_grad_(False)
    X.hidden={};X.gains={};X.gates=torch.nn.ModuleDict()
    for i in X.heads:
        layer=net.model.layers[i]
        X.gates[str(i)]=torch.nn.Linear(layer.input_layernorm.weight.numel(),1,device='cuda')
        def keep(module,args,kwargs,index=i):
            X.hidden[index]=kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        layer.self_attn.register_forward_pre_hook(keep,with_kwargs=True)
    return X.gates
def ordinary(net,tok):
    from torch.utils.checkpoint import checkpoint
    h=net.model(input_ids=tok,use_cache=False).last_hidden_state
    def loss(a,b):
        return F.cross_entropy(net.lm_head(a).flatten(0,1).float(),b.flatten(),reduction='sum')
    total=0.
    for j in range(0,tok.size(1)-1,64):
        y=tok[:,j+1:j+65];z=h[:,j:j+y.size(1)]
        total+=checkpoint(loss,z,y,use_reentrant=False) if torch.is_grad_enabled() else loss(z,y)
    return total/(tok.size(0)*(tok.size(1)-1))
def mean_gate(query=False):
    assert set(X.gains)==set(X.heads)
    return torch.stack([(v[:,-1] if query else v).mean() for v in X.gains.values()]).mean()
def train_gate(net,data,gates,r,s,docs):
    f=V/f'gate_{s}.pt';opt=torch.optim.AdamW(gates.parameters(),lr=.001)
    X.mode='gate';X.r=r;X.alpha=1.;X.custom=hook
    start=0;rows=[]
    if f.exists():
        a=torch.load(f,weights_only=False);gates.load_state_dict(a['params']);opt.load_state_dict(a['opt']);start=a['step'];rows=a['rows']
    for i in range(start,300):
        opt.zero_grad(set_to_none=True)
        rng=random.Random(710000+s*1000+i)
        items=[data.row(610000000+s*100000+i*4+k,rng.randint(1,8),k%2==1) for k in range(4)]
        val=[]
        for j in range(4):
            x,y,*_=items[j]
            ce=F.cross_entropy(transfer.scores(net,data,torch.tensor([x],device='cuda')),torch.tensor([y],device='cuda'))
            ((ce+.01*mean_gate())/8).backward()
            lm=ordinary(net,torch.as_tensor(docs[4*i+j:4*i+j+1],dtype=torch.long,device='cuda'))
            ((lm+.01*mean_gate())/8).backward()
            val.append([ce.item(),lm.item()])
        torch.nn.utils.clip_grad_norm_(gates.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (i+1)%10==0:
            rows.append(dict(step=i+1,vt=float(np.mean(val,0)[0]),text=float(np.mean(val,0)[1])))
            table(V/f'gate_{s}.csv',rows)
            save(f,dict(step=i+1,params=gates.state_dict(),opt=opt.state_dict(),rows=rows))
@torch.no_grad()
def ppl(net,docs,mode,r):
    X.mode=mode;X.alpha=float(mode in ('all','gate'));X.r=r;X.record=False;X.custom=hook if X.alpha else None
    vals=[];g=[]
    for j in range(0,200,4):
        vals.append(ordinary(net,torch.as_tensor(docs[j:j+4],device='cuda',dtype=torch.long)).item())
        if mode=='gate':g.append(mean_gate().item())
    v=math.exp(st.mean(vals));assert math.isfinite(v)
    return v,st.mean(g) if g else None
def experiment3():
    src=read(V/'gate_source.json')['arm'];r=choose(src,500)
    base=HERE/'corpus';doc=read(base/'docs.json')
    docs={k:np.load(base/(k+'.npy') if k!='wiki' else 'heldout.npy') for k in ['fine_eval','wiki','fine_train']}
    assert all(digest(x)==doc[k] for k,x in docs.items())
    train=docs.pop('fine_train');rows=[]
    for s in SEEDS:
        f=V/f'ppl_{s}.json'
        if f.exists():rows.extend(read(f));continue
        clear();net,data,_=load('new',s,src26(s))
        ref={k:ppl(net,x,'off',r)[0] for k,x in docs.items()};del net,_
        clear();net,data,_=load('new',s,V/f'{src}_{s}_500')
        gates=set_gates(net);train_gate(net,data,gates,r,s,train)
        for mode in ('all','question','gate','off'):
            result=dict(arm=src,seed=s,mode=mode,r=0 if mode=='off' else r)
            for k,x in docs.items():
                p,g=ppl(net,x,mode,r)
                result.update({k:p,k+'_base':ref[k],k+'_change':100*(p/ref[k]-1),k+'_gate':g})
            for dep in (16,32):
                for sh in (0,1):
                    w=measure(net,data,dep,sh,result['r'],mode=mode)
                    put(V/f'gate_{s}_{mode}_{dep}_{sh}.json',w)
                    result[f'd{dep}_{sh}']=w['result']['accuracy']
                    result[f'alpha{dep}_{sh}']=w['result']['query_gate']
            rows.append(result)
        put(f,rows[-4:]);clear();X.hidden={};X.gains={};del net,gates,_
    table(V/'ppl.csv',rows)
def experiment4():
    for i in range(1,len(PHRASES)):
        arm=f'zero{i}'
        for s in SEEDS:
            d=V/f'{arm}_{s}_0';d.mkdir(parents=True,exist_ok=True)
            if not (d/'adapter.pt').exists():(d/'adapter.pt').symlink_to(Path('..')/f'1a_{s}_500/adapter.pt')
            evaluate(arm,s,0,[12],i)
        choose(arm,0)
        for s in SEEDS:evaluate(arm,s,0,DEPTHS,i)
        cohort([f'p{i}'],100,i)
def interval(v):
    m=st.mean(v);w=4.30265273*st.stdev(v)/math.sqrt(3)
    return (m,m-w,m+w)
def report(stage):
    from PIL import Image,ImageDraw
    lines=['# Короткие связи, валидация Qwen3.5-2B','']
    answers=['1. Перенос за пределы разметки','2. Без разметки и с разметкой 1% / 10%','3. Стоимость переноса на тексте','4. Перефразировки','5. Текстовый Maze']
    sums=[];steps=[];curves=defaultdict(list);summary={};q={}
    for f in sorted(V.glob('*_r.json')):
        arm,n,_=f.stem.split('_');r=read(f)['r']
        for s in SEEDS:
            for dep in (12,*DEPTHS):
                for sh in (0,1):
                    for power in POWERS:
                        z=read(V/f'{arm}_{s}_{n}/v{dep}_{sh}_{power}.json')
                        prefix=dict(arm=arm,seed=s,updates=int(n),chosen=r)
                        a=z['result'];sums.append(dict(**prefix,**a))
                        q[arm,n,s,dep,sh,power]=a['accuracy']
                        for row in z['steps']:
                            steps.append(dict(**prefix,**row))
                            if dep==32 and not sh and power==r:
                                curves[arm,n,row['layer'],row['edge'],row['k']].append(row['hit'])
    table(V/'validation.csv',sums);table(V/'routes.csv',steps)
    h=['Ветка | шаги | r | D16 % | D32 % | Δ п. п. и 95% ДИ | успех | R-c 1–8 / 9–16 / 17–32','---|---:|---:|---:|---:|---|---|---']
    for arm,n in sorted({(x['arm'],str(x['updates']))for x in sums}):
        r=read(V/f'{arm}_{n}_r.json')['r']
        def values(d):return [100*q[arm,n,s,d,0,r] for s in SEEDS]
        delta=[50*sum(q[arm,n,s,d,0,r]-q['ctrl',n,s,d,0,0] for d in (16,32)) for s in SEEDS] if n in ('500','2000') else None
        stats='—';success='—'
        if delta:
            m,l,u=interval(delta);stats=f'{m:+.2f} [{l:+.2f}, {u:+.2f}]';success='да' if m>=5 and l>0 else 'нет'
        hit=[st.mean(v for layer in (11,15) for k in range(start,end+1) for v in curves[arm,n,layer,'R-c',k]) for start,end in ((1,8),(9,16),(17,32))]
        bands=' / '.join(f'{v:.4f}' for v in hit)
        a,b=st.mean(values(16)),st.mean(values(32));summary[arm,n]=f'{arm} ({n}), D32 {b:.2f}%, успех {success}, R-c {bands}'
        name=arm+(' '+PHRASES[int(arm[-1])] if arm.startswith(('p','zero')) else '')
        h.append(f'{name} | {n} | {r} | {a:.2f} | {b:.2f} | {stats} | {success} | {bands}')
        if arm=='ctrl':
            a,b=[100*st.mean(q[arm,n,s,k,0,0] for s in SEEDS) for k in (16,32)]
            h.append(f'LoRA | {n} | 0 | {a:.2f} | {b:.2f} | база | — | —')
    def answer(names):
        return '. '.join(v for (k,_),v in summary.items() if k in names)
    def late(arm):
        return st.mean(z for k in range(9,33) for l in (11,15) for z in curves[arm,'500',l,'R-c',k])
    def d32(arm):
        r=read(V/f'{arm}_500_r.json')['r']
        return st.mean(q[arm,'500',s,32,0,r] for s in SEEDS)
    verdict='пройдены' if late('1a')>=.98 and d32('1a')>=.95 else 'не пройдены'
    strict='пройден' if d32('1b')>=.90 else 'не пройден'
    answers[0]+=f" — пороги 1a {verdict} (R-c 9–32 {late('1a'):.4f}, D32 {100*d32('1a'):.2f}%), порог 1b {strict} ({100*d32('1b'):.2f}%), 1c {100*d32('1c'):.2f}%."

    if ('2a','500') in summary:answers[1]+=' — '+answer(['2a','2b','2c','2d'])
    if (V/'ppl.csv').exists():
        rows=list(csv.DictReader(open(V/'ppl.csv')))
        for mode in ('all','question','gate','off'):
            a=[v for v in rows if v['mode']==mode]
            av=lambda k:st.mean(float(v[k])for v in a)
            p,w,acc=av('fine_eval_change'),av('wiki_change'),av('d32_0')
            ok=max(p,w)<=3 and acc>=.95
            answers[2]+=f' · {mode}, ΔPPL FineWeb {p:+.2f}%, Wiki {w:+.2f}%, D32 {100*acc:.2f}%, порог {"пройден" if ok else "не пройден"}'
    if ('p1','100') in summary:answers[3]+=' — D32 до и после 100 шагов, '+', '.join(
        PHRASES[i]+' '+ ' → '.join(f"{100*st.mean(q[arm,n,s,32,0,read(V/f'{arm}_{n}_r.json')['r']] for s in SEEDS):.2f}%" for arm,n in [(f'zero{i}','0'),(f'p{i}','100')]) for i in range(1,6))
    if (ROOT/'REPORT_MAZE_TEXT_RU.md').exists():answers[4]+=' — '+(ROOT/'REPORT_MAZE_TEXT_RU.md').read_text().splitlines()[2]
    lines+=['\n\n'.join(x if ' — ' in x or ' · ' in x else x+' — ожидается' for x in answers),'',*h,'',
        'Сравнение с обычной LoRA без переноса на том же шаге. Прямой порядок, D16 и D32 поровну, парный t по трём seed. Успех от 5 п. п. при нижней границе выше нуля. Для каждого порядка на глубину 128 графов × 4 вопроса. В таблице r выбран по прямой D12, в том числе для контрольной ветки с переносом на оценке. Шаги обучения используют r 16 или 32, в исходной серии также встречались 4 и 8. Для перемешанных фактов причинная маска запрещает часть переходов.',
        'В links/validation.csv хранятся все r, оба порядка, отдельные seed, 4/4, восстановление маршрута и масса на цвете. В links/routes.csv приведены попадания и масса R-q и R-c по головам и k. Порог 0,98 на рисунке отмечен красным. В links/ppl.csv после пункта 7 сохраняются обе перплексии и средние гейты.']
    table(V/'hit_k.csv',[dict(arm=a,steps=n,layer=l,edge=e,k=k,hit=st.mean(v)) for (a,n,l,e,k),v in sorted(curves.items())])
    for n in ('500','2000'):
        im=Image.new('RGB',(800,410),'white');draw=ImageDraw.Draw(im)
        draw.line((35,27,780,27),fill='red');draw.text((3,16),'0.98',fill='red')
        for idx,a in enumerate(('1a','1b','2a','2b')):
            if (a,n) not in summary:continue
            for j,l in enumerate((11,15)):
                color=['#253987','#627fca','#c78014','#eda835','#227847','#6eb464','#a02d68','#d674b6'][idx*2+j]
                draw.line([(35+(k-1)*24,370-350*st.mean(curves[a,n,l,'R-c',k])) for k in range(1,33)],fill=color,width=2)
                draw.text((40+(idx*2+j)*90,385),f'{a} L{l}',fill=color)
        if ('2a',n) in summary or ('2b',n) in summary:im.save(V/f'hit_{n}.png')
    (ROOT/'REPORT_20261227_LINKS_RU.md').write_text('\n'.join(lines)+'\n')
    if stage=='03_links':
        a=Path(os.environ['LV'])/'results/loop27/REPORT_A_RU.md'
        b=ROOT/'20261227_attn_stability/REPORT_ATTN_STABILITY_20261227_RU.md'
        (ROOT/'SHORT_1_3_RU.md').write_text('# Пункты 1–3\n\n'+answers[0]+'\n\n'+'\n'.join(h)+'\n\n'+a.read_text()+'\n\n'+b.read_text())
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='04_fractions':
        import subprocess
        dory=HERE.parent/'ba_dory3a'/'research'/'dory3a'/'guard.py'
        subprocess.run([sys.executable,'-Bu',str(dory)],check=True,pass_fds=(8,9))
    {'03_links':experiment1,'04_fractions':experiment2,'07_gate':experiment3,'11_phrases':experiment4}[stage]()
    report(stage)
