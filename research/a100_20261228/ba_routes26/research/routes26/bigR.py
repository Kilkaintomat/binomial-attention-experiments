"""Paired VT validation, RHS supervision and labelled oracle controls."""
from baseR import *
from core import X,load,pack,prep,metrics,transfer,polynomial,torch,np,F,maps
from interventions import heads,sparse
from vt26 import src26,causal
from adapt import perplexity
from train import schedule
from kronR import Machine,normalize,relations,kron
from matrix22 import matrix
from supervised26 import right_edges
from functools import lru_cache

@lru_cache(40)
def sample(data,depth,split,seed):
    if split not in ('train','e_train'):
        return pack(data,depth,{'id':700000000,'valid':710000000,'pilot':720000000}[split])
    # Reconstruct real train graphs from the last 500 steps, keeping four counterfactual queries.
    chosen=[[],[]]
    for i in (range(1500,2000) if split=='train' else range(500,1000)):
        rng=random.Random((3011700000 if split=='train' else 740000000)+seed*100000+i)
        for k in range(8):
            dep=rng.randint(1,8)
            if dep==depth and len(chosen[k%2])<64:
                chosen[k%2].append(matrix(data,(40000000 if split=='train' else 750000000)+seed*100000+i*8+k,dep,bool(k%2)))
        if min(map(len,chosen))==64:break
    assert min(map(len,chosen))==64
    rows=[chosen[o][j][q] for q in range(4) for j in range(64) for o in (0,1)]
    x,y,p,colors,query,src=map(np.asarray,zip(*rows));q=int(query[0])
    left,chain=maps(data,x,q,depth)
    return dict(x=x,y=y,p=p,ptr=left,q=q,chain=chain)

def permuted(row,data,dep):
    # Reassign targets within each depth by a random feasible matching.
    x,p=row['x'],row['p'];q=row['q'];bad=p.copy()
    src=np.arange(len(data.start)+2,len(data.start)+528,4)
    for i,z in enumerate(x):
        rng=random.Random(1600000+1000*dep+i%128)
        levels=[[int(t) for t in src if z[t] in data.options]]
        for k in range(32):
            prev=set(levels[-1]);cur=[int(t) for t in src if p[i,t]!=t and p[i,t] in prev]
            assert len(cur)==4
            avail=[int(p[i,t])for t in cur if p[i,t]<t]
            for t in sorted(cur):
                if p[i,t]<t:
                    chosen=rng.choice([w for w in avail if w<t])
                    bad[i,t]=chosen;avail.remove(chosen)
            levels.append(cur)
        # One permutation shared by the four queries to each graph.
        group=levels[dep];target=group.copy();rng.shuffle(target)
        bad[i,q]=target[group.index(int(p[i,q]))]
    return bad

def route(p,q,d):
    ix=torch.arange(len(p),device=p.device);z=[ix*0+q]
    for _ in range(d+1):z.append(p[ix,z[-1]])
    return torch.stack(z,1)

def observe(i,a):
    # Record raw probabilities, even when the head is subsequently changed.
    for name,p in [('R',X.right),('L',X.z)]:
        u,t=p[:,:-1],p[:,1:]
        b=torch.arange(len(a),device=a.device)[:,None]
        selected=a.transpose(1,2)[b,u].float()
        hit=(selected.argmax(-1)==t[:,:,None]).float()
        mass=selected.gather(-1,t[...,None,None].expand(-1,-1,a.size(1),1)).squeeze(-1)
        vals=torch.stack([hit,mass,-(selected*selected.clamp_min(1.e-30).log()).sum(-1),selected[...,0]],-1)
        for typ,s in [('q',slice(0,1)),('c',slice(1,-1) if name=='L' else slice(1,None))]:
            key=(i,name+'_'+typ)
            X.obs[key]=X.obs.get(key,0)+vals[:,s].mean(1).sum(0)
        if name=='R':
            X.paths[i]=X.paths.get(i,0)+hit.prod(1).sum(0)

def change(i,out,a,v):
    if X.watch:observe(i,a.detach())
    if i not in X.chosen:return out
    y=out.clone()
    for h in X.chosen[i]:
        w=a[:,h];b=out[:,:,h];val=v[:,h]
        if X.supervise:
            for u,t in X.targets:
                valid=(u>=0)&(t<=u)
                p=w[torch.arange(len(a),device=a.device)[:,None],u,t].float().clamp_min(1e-30)
                X.losses.append(-p.log().masked_fill(~valid,0).sum()/valid.sum().clamp_min(1))
        m=X.mode
        if m=='plain':continue
        if m in ('raw','top1'):
            if X.exclude:
                w=w.clone();w[:,:,0]=0
                denom=w.float().sum(-1,True)
                w=torch.where(denom>0,w.float()/denom.clamp_min(1.e-20),torch.eye(w.size(-1),device=w.device)[None]).to(w.dtype)
            z=polynomial(w,val,X.r) if m=='raw' else sparse(val,w.argmax(-1),X.r)
        elif m in ('left','right','wrong','open'):
            p={'left':X.ptr,'right':X.old,'open':X.ptr}.get(m)
            if m=='wrong':p=X.bad
            z=sparse(val,p if m=='open' else causal(p),X.r)
        elif m in ('kron','mix'):
            ptr=relations(X.ptr,X.q,X.causal)
            if m=='mix':z=kron(val.float(),ptr,val.new_full((2,1,1),.5,dtype=torch.float),X.r).squeeze(-2)
            else:z=X.machine(val,ptr,X.r,X.hidden[i])
        else:raise ValueError(m)
        y[:,:,h]=(b.float()+X.gain*(z.float()-b.float())).to(out.dtype)
    return y
def setup(model,chosen,mode,r=1,alpha=1.,watch=False,supervise=False,exclude=False):
    X.custom=change;X.pre=None;X.track=False;X.chosen=heads(chosen)
    X.heads={i:[0] for i,m in enumerate(model.model.layers)if hasattr(m,'self_attn')} if watch else X.chosen
    X.mode=mode;X.r=r;X.gain=alpha;X.watch=watch;X.supervise=supervise;X.losses=[]
    X.exclude=exclude;X.obs={};X.paths={}

def install_machine(model):
    X.hidden={}
    for i,h in FIXED:
        def hook(m,args,kwargs,i=i):
            X.hidden[i]=args[0] if args else kwargs['hidden_states']
        model.model.layers[i].register_forward_pre_hook(hook,with_kwargs=True)
    return Machine(model.config.hidden_size).cuda()

def headrows(depth,order,split,n):
    res=[]
    for (i,key),stats in X.obs.items():
        for h,(hit,mass,entropy,sink) in enumerate((stats/n).tolist()):
            res.append(dict(split=split,depth=depth,order=order,layer=i,head=h,edge=key,hit=hit,mass=mass,entropy=entropy,sink=sink,path=float(X.paths[i][h]/n)))
    return res
def learned_grid():
    return [(kind,m,r,a)for kind in ('one','pair')for m in ('raw','top1')for r in GRID for a in (.5,1.)]
def configs(c,depth):
    op=c['kind']
    plain=('pair','plain',1,1.)
    if op=='map':return [plain]
    if op=='choose':return learned_grid()
    if op=='controls':
        grid=[plain]+[('pair',m,r,1.)for m in ('raw','top1','left','right','wrong')for r in (16,64,96)]
        return grid+[tuple(c['best'])]+([('one',*c['best'][1:])] if c.get('extra_one') else [])
    if op=='k_eval':
        return [('pair',m,96,1.) for m in ['kron','mix','left' if c['causal'] else 'open']]
    if c['arm']=='E0':return [plain]
    gain=c.get('gain',1.)
    if op=='e_select':return [('pair','raw',r,gain)for r in GRID]
    return [plain]+[('pair','raw',rr,gain)for rr in (GRID if depth in (16,32) else [c['r']])]

@torch.no_grad()
def evaluate(d,c):
    op=c['kind'];s=c['seed'];folder=path(c['source']) if c.get('source') else src26(s)
    model,data,_=load('new',s,src26(s) if op=='k_eval' else folder)
    if op=='k_eval':
        X.machine=install_machine(model);X.machine.load_state_dict(torch.load(folder/'tau.pt',map_location='cuda',weights_only=True));X.causal=c['causal']
    if op=='map':sets=[('train',range(1,9)),('valid',[12,16,32])]
    elif op in ('choose','e_select'):sets=[('valid',[12])]
    elif op=='controls':sets=[('valid',[16,32])]
    elif op=='k_eval':sets=[('valid',[12,16,32])]
    else:sets=[('e_train',range(1,9)),('id',range(1,9)),('valid',[12,16,32])]
    obs=[];out=[];bs=32 if os.getenv('TRY')=='1' else 8
    for split,depths in sets:
        for dep in depths:
            row=sample(data,dep,split,s)
            wrong=permuted(row,data,dep) if op=='controls' else None
            for order,offset in [('direct',0),('shuffle',1)]:
                ids=np.arange(offset,512,2);gold=row['y'][ids]
                signature=digest(row['x'][ids],gold)
                if split not in ('train','e_train'):checkhash(RUN/'inputs'/f'{split}_{dep}_{order}.json',signature)
                for k,(kind,m,r,gain) in enumerate(configs(c,dep)):
                    if split=='e_train' and m!='plain':continue
                    label=('selected' if k==16 else 'best_one') if op=='controls' and k>=16 else m
                    selected=op=='choose' or label in ('selected','best_one')
                    chosen=c['heads'][:1 if kind=='one' else 2] if selected or op.startswith('e_') else FIXED
                    watch=m=='plain' and op in ['map','e_eval']
                    setup(model,chosen,m,r,gain,watch=watch,exclude=selected)
                    dest=d/f'{split}_{dep}_{order}_{k}'
                    z=read(dest.with_suffix('.json'))
                    if not z:
                        allscores=[];hops=[]
                        for j in range(0,len(ids),bs):
                            ix=ids[j:j+bs];x=prep(row,ix);X.right=route(X.old,X.q,dep)
                            if m=='wrong':X.bad=torch.as_tensor(wrong[ix],device='cuda',dtype=torch.long)
                            if m in ('right','wrong','left','open'):
                                p=X.right if m in ('right','wrong') else X.z
                                u,t=p[:,:-1],p[:,1:];a=X.old if m=='right' else X.bad if m=='wrong' else X.ptr
                                actual=(a if m=='open' else causal(a)).gather(1,u)
                                hops.append((actual==t).cpu().numpy())
                            allscores.append(transfer.scores(model,data,x).float().cpu().numpy())
                        pred=np.concatenate(allscores)
                        assert np.isfinite(pred).all()
                        hit=np.concatenate(hops) if hops else None
                        hr=headrows(dep,order,split,len(ids)) if watch else []
                        if watch:assert len(hr)==192
                        met=metrics(pred,gold,order,dep,split=split,mode=label,operator=m,r=r,alpha=gain,subset=kind,
                            oracle=m in ('right','left','wrong','open','mix','kron'),hash=signature,
                            path=float(hit.all(1).mean()) if hops else '',hops=json.dumps(hit.mean(0).tolist()) if hops else '')
                        np.savez_compressed(dest.with_suffix('.npz'),scores=pred,y=gold)
                        z=dict(m=met,h=hr);put(dest.with_suffix('.json'),z)
                    assert z['m']['hash']==signature
                    out.append(z['m']);obs.extend(z['h']);table(d/'metrics.csv',out)
                    if obs:table(d/'heads.csv',obs)
                    pulse(d,n=len(out),mode=label,r=r,depth=dep,acc=out[-1]['acc'],order=order)
    extra={}
    if op=='e_eval':
        X.custom=None;extra['plain_ppl']=perplexity(model)
        if c['arm']!='E0':setup(model,c['heads'],'raw',c['r'],c['gain'])
        extra['ppl']=perplexity(model) if c['arm']!='E0' else extra['plain_ppl']
        extra['before']=read(path(c['source'])/'done.json')['before']
    done(d,conditions=len(out),**extra)


def train_targets(data,x,q,depths,device):
    g=right_edges(data,x,q)
    p=np.broadcast_to(np.arange(x.shape[1]),x.shape).copy()
    for u,t in g:np.put_along_axis(p,u,t,axis=1)
    p=torch.as_tensor(p,device=device)
    steps=torch.as_tensor(depths,device=device)
    z=route(p,q,max(depths))
    ix=torch.arange(len(z),device=device)
    labels=torch.as_tensor(x,device=device)[ix,z[ix,steps+1]]
    valid=torch.arange(z.size(1)-2,device=device)[None,:]<steps[:,None]
    return [(z[:,:1],z[:,1:2]),(z[:,1:-1].masked_fill(~valid,-1),z[:,2:])],labels

@torch.no_grad()
def pilot_hit(model,data,chosen,seed):
    model.eval();scores=[]
    for dep in range(1,9):
        row=sample(data,dep,'pilot',seed)
        setup(model,chosen,'plain',watch=True)
        for k in range(0,512,16):
            tokens=prep(row,slice(k,k+16));X.right=route(X.old,X.q,dep)
            transfer.scores(model,data,tokens)
        scores.extend(float(X.obs[i,'R_c'][h,0]/512)for i,h in chosen)
    return st.mean(scores)

def fit(d,c):
    seed=c['seed'];arm=c['arm'];steps=c['steps'];isK=arm=='K'
    chosen=c['heads'];micro=8 if os.getenv('TRY')=='1' else 2
    model,data,params=load('new',seed,src26(seed))
    X.custom=None;X.track=False;X.pre=None
    alpha=torch.nn.Parameter(torch.zeros((),device='cuda'))
    if isK:
        model.requires_grad_(False);X.machine=install_machine(model);X.causal=c['causal']
        params=dict(X.machine.named_parameters())
    init=digest(*(p.detach().cpu().numpy()for p in params.values()))
    before=None
    if not isK and arm!='pilot':
        ref=RUN/f'ppl_{seed}.json'
        if not ref.is_file():put(ref,dict(init=init,ppl=perplexity(model)))
        assert read(ref)['init']==init
        before=read(ref)['ppl']
    groups=[dict(params=list(params.values()))]
    if arm=='E2':groups.append(dict(params=[alpha],weight_decay=0.))
    opt=torch.optim.AdamW(groups,lr=.0001,weight_decay=.01)
    trace=[];times=[];start=0;stream='0'*64
    last=sorted(d.glob('step_*.pt'))
    if last:
        z=torch.load(last[-1],weights_only=False,map_location='cpu')
        with torch.no_grad():
            for n,p in params.items():p.copy_(z['params'][n])
            alpha.copy_(z['alpha'])
        opt.load_state_dict(z['opt']);start,stream,trace,times=z['state']
    model.train(not isK)
    for i in range(start,steps):
        torch.cuda.synchronize();tick=time.monotonic()
        rng=random.Random(740000000+seed*100000+i)
        depths=[rng.randint(1,8) for _ in range(8)]
        domain=750000000 if not isK and arm!='pilot' else (760000000 if isK else 770000000)
        batch=[data.row(domain+seed*100000+i*8+k,dep,bool(k%2)) for k,dep in enumerate(depths)]
        x=np.array([b[0]for b in batch]);y=np.array([b[1]for b in batch]);q=batch[0][2]
        stream=digest(bytes.fromhex(stream),x,y)
        mode='kron' if isK else 'raw' if arm in ('E2','E2-fix') else 'plain'
        gain=alpha if arm=='E2' else min(i/200.,1.) if arm=='E2-fix' else 1.
        r=32 if isK else rng.choice([16,32])
        for j,g in enumerate(opt.param_groups):g['lr']=schedule(i+1,steps)*(.001 if isK else .01 if j else .0001)
        opt.zero_grad(set_to_none=True);main=aux=0.
        for b in range(0,8,micro):
            sl=slice(b,b+micro)
            tokens=torch.as_tensor(x[sl],device='cuda')
            gold=torch.as_tensor(y[sl],device='cuda')
            setup(model,chosen,mode,r,gain,supervise=arm not in ('E0','K'))
            if isK:
                # The left route is a fully labelled diagnostic.
                p=np.broadcast_to(np.arange(x.shape[1]),tokens.shape).copy()
                for j,row in enumerate(x[sl]):
                    ids={row[t]:t for t in range(len(data.start),len(data.start)+528,4)}
                    p[j,q]=ids[row[q]]
                    for t in ids.values():p[j,t]=ids.get(row[t+2],t+2)
                X.ptr=torch.as_tensor(p,device='cuda');X.q=q
            elif arm!='E0':
                X.targets,labels=train_targets(data,x[sl],q,depths[sl],'cuda')
                assert torch.equal(labels,torch.as_tensor(data.options,device='cuda')[gold])
            if i==0 and b==0 and not isK:
                with torch.random.fork_rng(devices=[tokens.device.index]):
                    X.custom=None;baseline=transfer.scores(model,data,tokens).detach();X.custom=change
            scores=transfer.scores(model,data,tokens)
            if i==0 and b==0 and not isK:
                assert torch.equal(scores.detach(),baseline)
                put(d/'identity.json',dict(ok=True))
            ce=F.cross_entropy(scores,gold)
            if X.supervise:assert len(X.losses)==4
            reg=torch.stack(X.losses).mean() if X.losses else ce.new_zeros(())
            ((ce+c.get('lam',0.)*reg)*micro/8).backward()
            main+=ce.item()*micro/8;aux+=reg.item()*micro/8
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']],1.,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize();times.append(time.monotonic()-tick)
        j=i+1
        trace.append(dict(step=j,loss=main,edge_loss=aux,alpha=float(gain),r=r,seconds=times[-1]))
        if j==1 or j%10==0 or j==steps:
            pulse(d,**trace[-1]);table(d/'trace.csv',trace)
        if j%500==0 or j==steps:
            save(d/f'step_{j:05}.pt',dict(params={n:p.detach().cpu()for n,p in params.items()},alpha=alpha.detach().cpu(),
                opt=opt.state_dict(),state=(j,stream,trace,times)))
    extra={}
    if isK:
        save(d/'tau.pt',X.machine.state_dict())
        extra.update(tau=normalize(X.machine.raw.detach()).cpu().tolist())
    else:
        save(d/'adapter.pt',{n:p.detach().cpu()for n,p in params.items()})
        if arm=='pilot':extra['hit']=pilot_hit(model,data,chosen,seed)
    done(d,arm=arm,seed=seed,init=init,stream=stream,steps=steps,alpha=float(alpha.detach()) if arm=='E2' else 1.,
         before=before,seconds=sum(times),median_s=timing(times),**extra)
if __name__=='__main__':
    dest,c=jobargs()
    (fit if c['kind']=='fit' else evaluate)(dest,c)
