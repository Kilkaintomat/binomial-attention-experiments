from common18 import *
from soft22 import *
from data22 import *
import numpy as np
from train import schedule
POWERS=(1,2,4,8,16,32,64)
class Observer:
    def __init__(self):self.stats={}
    def set(self,task,d,x,src,legal):
        b,n=x.shape[:2];self.multi=None
        if task in ('vt','fullvt'):self.q=-2;self.src=src;return
        if task in ('clutrr','doors'):
            self.q=-1;self.src=torch.zeros(b,dtype=torch.long,device=x.device);return
        if task=='nodes':
            self.q=0;self.multi=legal[:,0].float();self.multi[:,0]=0.;return
        if task in ('masked','free'):
            self.q=-64
            links=(x[:,5:516:8]==128).long().argmax(1)
            first=x[torch.arange(b,device=x.device),7+8*links]
            self.src=n-64+first.long()-128;return
        if task=='two':
            self.q=-d-2
            mask=(x==x[:,self.q,None]) & (x.roll(-1,1)==x[:,self.q+1,None]);mask[:,self.q:]=False
            self.src=mask.long().argmax(1)+2
        if task=='step':
            self.q=-4;ops=x.roll(-1,1)
            self.src=((x==x[:,self.q,None])&(ops>=32)&(ops<=40)).long().argmax(1)+2
        if task=='pronto':
            self.q=-7;ops=x.roll(1,1)
            self.src=((x==x[:,self.q,None])&((ops==5)|(ops==7))).long().argmax(1)+1
        if task=='phop':
            self.q=-d-2;idx=torch.arange(n,device=x.device)
            self.src=((x==x[:,self.q,None])&(idx<n+self.q)).long().mul(idx).amax(1)+1
    def __call__(self,i,b,a,t):
        rows=a[:,:,self.q,:].float()
        mass=(rows*self.multi[:,None]).sum(-1) if self.multi is not None else rows.gather(-1,self.src[:,None,None].expand(-1,rows.size(1),1)).squeeze(-1)
        vals=torch.stack([mass,-(rows*rows.clamp_min(1e-30).log()).sum(-1),rows[...,0],torch.ones_like(mass)],-1)
        self.stats[i]=self.stats.get(i,0)+vals.sum(0)
    def finish(self,dest,tag):
        rows=[]
        for i,col in sorted(self.stats.items()):
            for j,(s,e,b,n) in enumerate(col.tolist()):
                s/=n
                rows.append(dict(tag=tag,block=i+1,head=j+1,s=s,entropy=e/n,sink=b/n,s16=s**16,s32=s**32))
        table(dest/('heads_'+tag+'.csv'),rows)
        return max(r['s'] for r in rows)

def choices(method):
    if method=='L':return [(1,l) for l in (1,2,4,8)]
    if method in ('V0','V0+','extra'):return [(1,1)]
    return [(r,1) for r in POWERS]

def pick(method,stage,i,seed):
    rr=random.Random(1442+seed*100000+i)
    if method=='L':return 1,rr.choice(((1,2),(1,2,3),(1,2,3,4))[stage])
    return (rr.choice(((1,2),(2,4),(2,4,8))[stage]) if len(choices(method))>1 else 1),1
def prepare(data,cfg,device):
    x,y,src,legal=data
    if cfg.get('padding')=='compact':
        shift=int((x[0]!=0).argmax())
        assert not x[:,:shift].any()
        x=x[:,shift:]
        if src is not None:src=np.where(src>=0,src-shift,src)
    return convert((x,y,src,legal),device)
def update(m,opt,cfg,i,stage,data,device):
    x,y,src,legal=prepare(data,cfg,device)
    r,l=pick(cfg['method'],stage,i,cfg['seed'])
    opt.param_groups[0]['lr']=cfg['lr']*schedule(i+1,cfg['steps'])
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
        z,reg=m(x,src,legal,r,l)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        if cfg['method']=='H':loss=loss+.01*min(1.,i/(cfg['steps']*.25))*reg
        if cfg['method']=='O':loss=loss+.1*reg
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),r,l
def orders(task):
    if task in MAZE:return ['native','retarget']
    if task=='phop':return ['no_adjacent']
    if task=='clutrr':return ['native']
    return ['direct','shuffle']

@torch.no_grad()
def evaluate(m,cfg,depths,r,l,n,domain=0,observe=None,length=None,device='cuda'):
    m.eval();records=[];task=cfg['task'];maze=task in MAZE
    length=length or cfg['length']
    if maze:depths=[12] if domain==12 else [8]
    if task=='clutrr':depths=[2,3,4]
    if cfg.get('debug'):depths=[1]
    for depth in depths:
        for order in orders(task):
            data=validation(task,depth,order,n,length,domain)
            n=len(data[0]);pp=[]
            for j in range(0,n,16):
                x,y,src,legal=prepare([z[j:j+16] if z is not None else None for z in data],cfg,device)
                if observe is not None:observe.set(task,depth,x,src,legal)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                    z,_=m(x,src,legal,r,l,observe)
                assert torch.isfinite(z).all()
                pp.append(z.argmax(-1).cpu().numpy())
            p=np.concatenate(pp);gold=data[1]
            hits=(p==gold).all(1);groups=group_size(task,depth)
            const=joint=changed=None
            if groups>1:
                g=p.reshape(-1,groups)
                const=float((g==g[:,0:1]).all(1).mean())
                joint=float(hits.reshape(-1,groups).all(1).mean())
            if maze:
                if order=='native':old=p
                else:changed=float((old!=p).any(1).mean())
            recall=float(np.mean([(p.reshape(-1)[gold.reshape(-1)==k]==k).mean() for k in np.unique(gold)])) if not maze else None
            records.append(dict(macro_recall=recall,depth=depth,order=order,n=n,r=r,L=l,length=length,accuracy=float(hits.mean()),constant=const,
                all_correct=joint,changed=changed,hash=digest(*[t for t in data if t is not None])))
    m.train()
    return records
def measure(rows,task):
    if task in MAZE:return rows[0]['accuracy']
    return float(np.mean([r['accuracy'] for r in rows]))
def optimizer(m,lr,device):
    return torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,fused=device=='cuda')
def getnet(cfg,device):
    torch.manual_seed(cfg['seed'])
    if cfg.get('arch')=='hybrid':
        from hybrid22 import Hybrid
        return Hybrid(cfg).to(device)
    return Net(cfg).to(device)
def small(cfg,dest,device='cuda'):
    torch.set_num_threads(2)
    if device=='cuda':paramspec(cfg,cfg['seed'])
    seed=cfg['seed'];method=cfg['method'];task=cfg['task'];steps=cfg['steps'];pilot=cfg.get('pilot',False)
    maze=task in MAZE;heads=not pilot
    m=getnet(cfg,device);opt=optimizer(m,cfg['lr'],device)
    init=digest(*(p.detach().cpu().numpy() for p in m.parameters()))
    stage=2 if maze else 0;start=0;elapsed=0.;curve=[];bounds=[]
    ck=dest/'resume.pt';h0=None
    if ck.exists():
        a=torch.load(ck,map_location=device,weights_only=True);m.load_state_dict(a['model']);opt.load_state_dict(a['opt'])
        start=a['step'];stage=a['stage'];curve=a['curve'];elapsed=a['elapsed'];bounds=a['bounds'];h0=a['before'];stream=a['stream']
    else:
        stream='0'*64
        if heads:
            o=Observer();evaluate(m,cfg,range(1,9),1,1,512,0,o,device=device);h0=o.finish(dest,'before')
    tick=time.monotonic()
    fixed=cfg.get('bounds')
    for i in range(start,steps):
        if fixed and not maze:stage=sum(i>=k for k in fixed)
        data=train_batch(cfg,i,stage,seed)
        stream=hashlib.sha256(bytes.fromhex(stream)+b''.join(z.tobytes() for z in data if z is not None)).hexdigest()
        loss,r,l=update(m,opt,cfg,i,stage,data,device)
        j=i+1
        if j==1 or j%100==0 or j==steps:
            beta=float(torch.stack([b.beta.exp().mean() for b in m.blocks[2:4]]).mean().item()) if method=='T' else 1.
            entry=dict(step=j,loss=loss,stage=stage,r=r,L=l,lr=opt.param_groups[0]['lr'],beta=beta,seconds=elapsed+time.monotonic()-tick,probe=None)
            if not maze and stage<2 and not fixed and (j%500==0 or j==steps):
                probe=evaluate(m,cfg,range(1,(2,4)[stage]+1),1,1,64,1,device=device)
                entry['probe']=measure(probe,task)
                if entry['probe']>=.95 or j-(bounds[-1] if bounds else 0)>=4000:
                    bounds.append(j);stage+=1
            curve.append(entry);table(dest/'trace.csv',curve)
            report(dest,**entry)
        if j%1000==0 or j==steps:
            save(ck,dict(model=m.state_dict(),opt=opt.state_dict(),step=j,stage=stage,curve=curve,elapsed=elapsed+time.monotonic()-tick,bounds=bounds,before=h0,stream=stream))
    elapsed+=time.monotonic()-tick
    save(dest/'model.pt',m.state_dict())
    if cfg.get('reference'):
        old=read(Path(cfg['reference'])/'done.json')
        assert old['stream']==stream,'paired training data mismatch'
    candidates=[];allval=[]
    for r,l in ([choices(method)[min(1,len(choices(method))-1)]] if pilot else choices(method)):
        rows=evaluate(m,cfg,range(1,9) if pilot else [12],r,l,512,2 if pilot or maze else 0,device=device)
        candidates.append((measure(rows,task),r,l));allval.extend(rows)
    table(dest/'grid.csv',allval)
    ood,r,l=max(candidates,key=lambda v:v[0])
    observer=Observer() if heads else None
    ids=allval if pilot else evaluate(m,cfg,range(1,9),r,l,512,0,observer,device=device)
    score=measure(ids,task)
    if task=='clutrr':
        score=float(np.mean([v['macro_recall'] for v in ids]))
    h1=observer.finish(dest,'after') if heads else None
    other=[]
    if not pilot and maze and cfg.get('arch')=='hybrid':
        other+=evaluate(m,cfg,[12],r,l,1000,12,length=1301,device=device)
    if not pilot and not maze:
        if task in ('vt','fullvt','step','pronto','phop') and not cfg.get('debug'):other+=evaluate(m,cfg,[16,32],r,l,512,5,device=device)
        if task=='two':other+=evaluate(m,cfg,[16],r,l,512,5,device=device)
        if task in ('pronto','phop'):other+=evaluate(m,cfg,DEPTHS+(16,32),r,l,512,5,length=1024,device=device)
    if cfg.get('debug'):
        x,y,src,legal=prepare(train_batch(cfg,0,0,seed),cfg,device)
        with torch.no_grad():pred=m(x,src,legal)[0].argmax(-1)
        put(dest/'fixed_batch.json',dict(accuracy=float((pred==y).float().mean()),fresh=score))
    table(dest/'validation.csv',ids+other)
    hit12=measure([z for z in ids if z['depth']<=2],task) if not maze else score
    change=ids[1]['changed'] if maze else None
    passed=(score>=(.9 if task=='nodes' else .5) and change>0) if maze else (score>=.9 and (task!='two' or hit12>=.9))
    oracle_gap=None
    if not pilot and not maze and method=='B-lin' and task in ('vt','two') and cfg.get('arch')!='hybrid':
        mods=('oracle','oracle_causal','top1','top4','top16','no_sink') if task=='vt' else ('mixture',)
        for mod in mods:
            for block in m.blocks[2:4]:block.mode=mod
            obs=Observer() if heads else None
            checks=evaluate(m,cfg,range(1,9),r,l,512,0,obs,device=device)
            checks+=evaluate(m,cfg,[12],r,l,512,0,obs,device=device)
            checks+=evaluate(m,cfg,[16,32] if task=='vt' else [16],r,l,512,5,device=device)
            if heads:obs.finish(dest,mod)
            if mod=='oracle':oracle_gap=measure([a for a in checks if a['depth']==12],task)-ood
            table(dest/(mod+'.csv'),checks)
    if not pilot and len(choices(method))>1 and task not in ('clutrr',) and not maze:
        grid=[]
        for rc,lc in choices(method):
            grid+=evaluate(m,cfg,[16] if task=='two' else [16,32],rc,lc,512,5,device=device)
        table(dest/'extrapolation_curve.csv',grid)
    if not pilot and not maze:
        depth_scores={d:measure([row for row in ids if row['depth']==d],task) for d in sorted(set(row['depth'] for row in ids))}
        put(dest/'id_by_depth.json',dict(scores=depth_scores,minimum=min(depth_scores.values()),all_ge90=min(depth_scores.values())>=.9))
    put(dest/'done.json',dict(steps=steps,seed=seed,seconds=elapsed,init=init,stream=stream,parameters=sum(t.numel() for t in m.parameters()),sbar=h1 if task not in ('clutrr','doors') else None,before=h0 if task not in ('clutrr','doors') else None,
        maze12=other[0]['accuracy'] if maze and other else None,val_id=score,oracle_gap=oracle_gap,val_ood=ood if not pilot and not maze and task!='clutrr' else None,shallow=hit12,changed=change,passed=bool(passed),bounds=fixed or bounds,r=r,L=l,
        d16=measure([row for row in other if row['depth']==16 and row['length']==cfg['length']],task) if heads and task not in MAZE+('clutrr',) and not cfg.get('debug') else None,d32=measure([row for row in other if row['depth']==32 and row['length']==cfg['length']],task) if heads and task not in MAZE+('two','clutrr') and not cfg.get('debug') else None))
if __name__=='__main__':small(state(),output())
