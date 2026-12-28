from core import *
def heads(pairs):
    out={}
    for layer,h in pairs:out.setdefault(int(layer),[]).append(int(h))
    return out
def sparse(v,idx,r,p=0):
    # Exact binomial recurrence. A row of the signal has one successor.
    z=v.float();acc=0.;j=torch.arange(v.size(0),device=v.device)[:,None]
    if p:div=torch.arange(1,v.size(1)+1,device=v.device)[None,:,None]
    for _ in range(r):
        nxt=z[j,idx]
        if p:nxt=nxt*(1-p)+p*z.cumsum(1)/div
        z=(z+nxt)*.5;acc=(acc+nxt)*.5
    return (acc/(1.-2.**-r)).to(v.dtype)
def redistribute(a,top,sink):
    if not sink:
        t=a.float().clone();t[...,0]=0.;den=t.sum(-1,keepdim=True)
        a=torch.where(den>0,t/den.clamp_min(1e-30),a.float()).to(a.dtype)
    if top:
        t,idx=a.topk(top,-1)
        a=torch.zeros_like(a).scatter(-1,idx,t/t.sum(-1,keepdim=True))
    return a
def intervene(i,out,a,v):
    w=X.op
    y=out.clone()
    for h in X.heads[i]:
        b=out[:,:,h]
        if w['kind']=='learned':
            z=polynomial(redistribute(a[:,h],w['top'],w['sink']),v[:,h],w['r'])
        else:
            p=X.old if w.get('old') else X.ptr
            if w.get('causal'):
                k=torch.arange(p.size(-1),device=p.device)[None,:]
                p=torch.where(p<=k,p,k)
            z=sparse(v[:,h],p,w['r'],w.get('noise',0.))
        y[:,:,h]=(b.float()+w['alpha']*(z.float()-b.float())).to(y.dtype)
    return y
def shot(name):
    return done('A4_'+name)
def grid(c):
    tag=c['tag'];phase=c['phase'];a=done('D_train_'+tag) if tag.isdigit() else shot(tag)
    ref=[[15,5],[11,4]];one=[[11,1]]
    if phase=='C':sets={'best2':[z[1:] for z in done('C_train')['top'][:2]]}
    else:sets={'pair':ref,'L11H1':one,'sq03':a.get('selected',[])}
    if phase in ('A1','C','D1'):
        for (name,group),causal,r,alpha in itertools.product(sets.items(),(False,True),(64,32,16,8),(1.,.5,.25)):
            if group:yield dict(kind='oracle',group=name,heads=group,causal=causal,r=r,alpha=alpha)
        if phase!='C':
            for causal in (True,False):yield dict(kind='oracle',group='legacy',heads=ref,causal=causal,r=64,alpha=1.,old=True)
    if phase in ('A2','D2'):
        for noise in (0.,.02,.05,.1,.2,.3,.4,.6):
            yield dict(kind='oracle',group='pair',heads=ref,r=64,alpha=1.,noise=noise)
    if phase=='A3':
        for name,group in [('L11H1',one),('sq03',a.get('selected',[]))]:
            if group:
                for r,alpha,top,sink in itertools.product((8,16,32,64),(.1,.25,.5,1.),(0,1,4),(True,False)):
                    yield dict(kind='learned',group=name,heads=group,r=r,alpha=alpha,top=top,sink=sink)
    if phase=='D3':
        best=done('A3_new')['best']
        yield best
def point(rows,d,order='direct'):
    return next(u['acc'] for u in rows if u['depth']==d and u['order']==order)
@torch.no_grad()
def noisy(data,d,p):
    row=pack(data,d);z=row['chain'][::2];index=np.arange(len(z))
    pos=torch.tensor(row['ptr'][::2],device='cuda')
    v=torch.zeros((*pos.shape,1),device='cuda');v[index,z[:,-1],0]=1
    hit=float(sparse(v,pos,64,p)[:,row['q'],0].mean())
    real=float((1-p+p*((z[:,1:]<=z[:,:-1])/(z[:,:-1]+1))).mean())
    return hit,real
def work(dest,c):
    tag=c['tag'];ph=c['phase']
    cp=NEW if tag=='new' else folder('D_train_'+tag) if tag.isdigit() else folder('C_train') if tag=='base17' else None
    model,data,_=load('new' if tag.isdigit() else tag,checkpoint=cp)
    ops=list(grid(c));assert ops
    put(dest/'conditions.json',ops)
    rows=[];noise=[];cache={};direct=[];winners=[];a1={}
    for i,w in enumerate(ops):
        key=json.dumps({k:v for k,v in w.items() if k!='group'},sort_keys=True)
        if key not in cache:
            ds=[8,16,32] if 'noise' in w else DS
            orders=['direct'] if 'noise' in w else ['direct','shuffle']
            X.custom=intervene;X.op=w;X.heads=heads(w['heads'])
            p=dest/f'g{i:03d}'
            cache[key]=evaluate(model,data,p,ds,orders,bs=16 if os.getenv('TRY')=='1' else 8)[0]
        rr=cache[key]
        put(dest/'progress.json',dict(condition=i+1,total=len(ops),D16=point(rr,16)))
        for v in rr:
            rows.append(dict(condition=i,group=w['group'],kind=w['kind'],r=w['r'],alpha=w['alpha'],top=w.get('top'),sink=w.get('sink'),causal=w.get('causal'),noise=w.get('noise'),**v))
        if 'noise' in w:
            s=1-w['noise']
            for d in ds:
                mass,real=noisy(data,d,w['noise'])
                noise.append(dict(depth=d,s=s,effective_s=real,forecast=s**d,mass=mass,accuracy=point(rr,d)))
            table(dest/'noise_curve.csv',noise)
        elif ph=='A3':
            winners.append((point(rr,12),-w['r'],-w['alpha'],-int(w['top']),int(w['sink']),-i))
            if w['group']=='L11H1':direct.append(point(rr,12))
        elif w['group'] in ('pair','best2') and w['r']==64 and w['alpha']==1:
            name='causal' if w['causal'] else 'oracle'
            a1[name]=dict(d32=point(rr,32),shuffle8=point(rr,8,'shuffle'),shuffle16=point(rr,16,'shuffle'),shuffle32=point(rr,32,'shuffle'))
        table(dest/'grid.csv',rows)
    if ph=='A3':
        best=ops[-max(winners)[-1]]
        finish(dest,best=best,d12=max(winners)[0],one=max(direct),n=len(ops))
    elif noise:
        sstar=min((z['s'] for z in noise if z['depth']==16 and z['accuracy']>=.9),default=None)
        finish(dest,sstar=sstar,n=len(ops))
    else:finish(dest,n=len(ops),**a1)
if __name__=='__main__':work(*args())
