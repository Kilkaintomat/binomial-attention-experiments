"""Pipeline probes with the same GQA blocks as the text Maze."""
from baseR import *
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from soft22 import Net
from train import schedule
from tiny26 import cases
from tiny import verify

class Zero(nn.Module):
    def forward(self,x):return x*0

def make(c,device):
    ar=c['kind']=='ar';short=c['kind']=='short'
    m=Net(dict(task='vt',dim=256,blocks=4,length=530,method=c['method'] if not ar else 'V0')).to(device)
    if ar:
        if c['method']=='two':
            m.blocks=nn.ModuleList(m.blocks[:2])
            for blk in m.blocks:blk.ff=Zero()
        m.head=nn.Linear(256,c['values']).to(device)
    return m

def ar_batch(seed,n,v,b,allq=False):
    g=np.random.default_rng(seed)
    keys=g.random((b,64)).argsort(1)[:,:n]+128
    vals=g.integers(0,v,(b,n))
    q=np.tile(np.arange(n),b) if allq else g.integers(0,n,b)
    ids=np.arange(len(q))//(n if allq else 1)
    pairs=np.stack((keys,vals+16),-1).reshape(b,-1)
    x=np.concatenate([pairs[ids],np.tile([1,0,4],(len(q),1))],axis=1)
    x[:,-2]=keys[ids,q]
    return x,vals[ids,q],None

def short_batch(seed,c,b,full=False,order='direct',nm=None):
    rows=[];rng=random.Random(seed)
    nq=4 if full else c['questions']
    for j in range(b//nq):
        cells=cases(c['depth'],seed+j,order if full else ('shuffle' if j%2 else 'direct'),nm or c['names'])
        rows.extend(cells if nq==4 else [cells[rng.randrange(4)]])
    if full:
        for x,y in rows:verify(x,y,c['depth'])
    x,y=map(np.asarray,zip(*rows))
    return np.concatenate([x,np.full((b,1),5)],1),y,None

def masked_batch(seed,b,bounds,full=False,order='direct'):
    # Four parallel chains, order independent of the arbitrary variable identifiers.
    g=np.random.default_rng(seed);n=132
    names=g.random((b,192)).argsort(1)[:,:n]+128
    colors=g.random((b,4)).argsort(1)
    idx=np.arange(b)[:,None]
    direct=(g.random((b,n))+np.arange(n)[None,:]//4).argsort(1)
    shuf=g.random((b,n)).argsort(1)
    use=np.full(b,order=='shuffle') if full else np.arange(b)%2==1
    perm=np.where(use[:,None],shuf,direct)
    inv=perm.argsort(1)
    rhs=np.concatenate((colors+16,names[:,:-4]),1)
    facts=np.stack([names[idx,perm],np.where(perm<4,2,3),rhs[idx,perm],np.ones_like(perm)],-1)
    dep=g.integers(bounds[0],bounds[1]+1,b)
    query=np.tile(np.arange(4),b) if full else g.integers(0,4,b)
    who=np.arange(len(query))//(4 if full else 1)
    i=4*dep[who]+query
    x=np.column_stack([facts[who].reshape(len(query),-1),np.full(len(i),6),names[who,i],np.full(len(i),5)])
    ptr=np.broadcast_to(np.arange(x.shape[1]),x.shape).copy()
    targets=4*inv[idx,np.maximum(0,perm-4)]+2
    ptr[:,2:n*4:4]=np.where(perm>=4,targets,np.arange(n)*4+2)[who]
    ptr[:,-2]=4*inv[who,i]+2
    return x,colors[who,query],np.minimum(ptr,np.arange(x.shape[1]))
def forward(m,batch,device,method,r=1,loops=1):
    x,y,p=batch;tokens=torch.as_tensor(x,device=device)
    n=tokens.size(1)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
        z=m.emb(tokens)+m.pos.weight[:n]
        mask=None
        if p is not None:
            mask=torch.eye(n,device=device,dtype=torch.bool).expand(len(x),n,n).clone()
            mask.scatter_(2,torch.as_tensor(p,device=device)[:,:,None],True)
        ix=list(range(len(m.blocks))) if method!='L' else [0,1]+[2,3]*loops
        for i in ix:
            opt=dict(mask=mask[:,None] if mask is not None and i>=2 else None,
                     causal=True,observe=None,r=r,triangle=m.triangle[:n,:n],aux=[],valid=n)
            z=m.blocks[i](z,opt,i)
        # Read the variable, not the punctuation after it.
        return m.head(m.norm(z[:,-2])).float()
def trainbatch(c,i,b):
    seed=800000000+c['seed']*1000000+64*i
    if c['kind']=='ar':return ar_batch(seed,c['n'],c['values'],b)
    if c['kind']=='short':return short_batch(seed,c,b)
    return masked_batch(seed,b,[(1,2),(3,4),(5,8)][min(2,i*3//c['steps'])])

@torch.no_grad()
def score(m,c,d,device,smoke=False):
    m.eval();kind=c['kind'];name=c['method'];rows_out=[]
    if kind=='ar':grid=[(c['n'],'random','direct',1,1)]
    elif kind=='short':grid=[(c['depth'],nm,o,1,1)for nm in ['fixed','random']for o in ('direct','shuffle')]
    else:
        rs=[16,32,64,128] if name=='B-lin' else [1]
        loops=[4,8] if name=='L' else [1]
        grid=[(dep,'random',o,r,l)for dep in ((12,16,32) if smoke else (16,32) if c.get('fresh') else (12,))for o in ('direct','shuffle')for r in rs for l in loops]
    for dep,nm,o,r,l in grid:
        seed=870000000+10000*dep+(1000 if o=='shuffle' else 0)
        if kind=='ar':batch=ar_batch(seed,c['n'],c['values'],4 if smoke else 512,True)
        elif kind=='short':batch=short_batch(seed,c,8 if smoke else 256,True,o,nm)
        else:batch=masked_batch(seed,2 if smoke else 64,(dep,dep),True,o)
        x,y,p=batch;bs=8 if kind=='masked' else 128
        def logits(a):
            return np.concatenate([forward(m,(a[j:j+bs],y[j:j+bs],None if p is None else p[j:j+bs]),device,name,r,l).cpu().numpy()for j in range(0,len(x),bs)])
        pred=logits(x);assert np.isfinite(pred).all()
        ans=pred.argmax(1);hit=ans==y;q=c.get('n',4)
        delta=np.abs(pred-np.roll(pred.reshape(-1,q,pred.shape[-1]),1,axis=1).reshape(pred.shape)).mean()
        extra={};acc2=''
        if kind=='short':
            x2=x.copy();ix=(x>=16)&(x<=19);x2[ix]=16+(x[ix]-15)%4
            other=logits(x2);acc2=float((other.argmax(1)==(y+1)%4).mean())
            extra['rotated']=other
        fname=f'{dep}_{nm}_{o}_{r}_{l}'
        np.savez_compressed(d/(fname+'.npz'),pred=pred,gold=y,**extra)
        rows_out.append(dict(depth=dep,order=o,names=nm,r=r,loops=l,acc=float(hit.mean()),
            all_correct=float(hit.reshape(-1,q).all(1).mean()),change=float(delta),rotated=acc2,n=len(y),hash=digest(x,y)))
    table(d/'metrics.csv',rows_out)
    return rows_out

def run(d,c,device='cuda',smoke=False):
    seed=c['seed'];kind=c['kind'];name=c['method']
    torch.manual_seed(seed);torch.set_num_threads(2)
    m=make(c,device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    b=4 if smoke else {'ar':256,'short':32,'masked':16}[kind]
    if c.get('fresh'):
        assert read(RUN/('mask_'+name+'.json'))
        z=torch.load(path(c['source'])/'resume.pt',map_location=device,weights_only=False)
        m.load_state_dict(z['net'])
        vals=score(m,c,d,device,smoke)
        return done(d,conditions=len(vals),steps=z['meta'][2])
    trace=[];times=[];ck=d/'resume.pt';start=0;stream='0'*64
    init=digest(*(p.detach().cpu().numpy()for p in m.parameters()))
    if ck.exists():
        z=torch.load(ck,map_location=device,weights_only=False);m.load_state_dict(z['net']);opt.load_state_dict(z['opt'])
        trace,times,start,stream=z['meta']
    for i in range(start,c['steps']):
        batch=trainbatch(c,i,b);stream=digest(bytes.fromhex(stream),*batch[:2])
        rng=random.Random(i+seed*1000000)
        r=rng.choice([8,16]) if name=='B-lin' else 1
        loops=rng.randint(1,4) if name=='L' else 1
        opt.param_groups[0]['lr']=.001 if kind=='ar' else .0003*schedule(i+1,c['steps'])
        if device=='cuda':torch.cuda.synchronize()
        tick=time.monotonic();opt.zero_grad(set_to_none=True)
        scores=forward(m,batch,device,name,r,loops)
        loss=F.cross_entropy(scores,torch.as_tensor(batch[1],device=device))
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if device=='cuda':torch.cuda.synchronize()
        times.append(time.monotonic()-tick);j=i+1
        if j==1 or j%200==0 or j==c['steps']:
            z=dict(step=j,loss=float(loss.detach()),r=r,loops=loops)
            trace.append(z);table(d/'trace.csv',trace);pulse(d,**z)
        if j%1000==0 or j==c['steps']:
            save(ck,dict(net=m.state_dict(),opt=opt.state_dict(),meta=(trace,times,j,stream)))
    vals=score(m,c,d,device,smoke)
    rows_used=[z for z in vals if z['names']=='random']
    done(d,steps=c['steps'],minimum=min(z['acc']for z in rows_used),init=init,stream=stream,
        seconds=sum(times),median_s=timing(times),parameters=sum(p.numel()for p in m.parameters()))



def audit(d):
    # Compare loader, causal mask, position indices, query readout and loss to the original blocks.
    import mazeR
    checks=[];torch.set_num_threads(2)
    for n in (4,8):
        for v in (4,16):
            c=dict(kind='ar',method='full',values=v,n=n,seed=11)
            x,y,p=ar_batch(1611,n,v,32,True)
            for seq,answer in zip(x,y):
                assert dict(zip(seq[:2*n:2],seq[1:2*n:2]))[seq[-2]]-16==answer
            m=make(c,'cpu');out=forward(m,(x,y,p),'cpu','full')
            ref=m(torch.as_tensor(x[:,:-1]))[0][:,0]
            torch.testing.assert_close(out,ref,atol=2e-5,rtol=2e-5)
            changed=x.copy();changed[:,-1]=91
            z=torch.as_tensor(changed)
            original=out;counter=forward(m,(changed,y,p),"cpu","full")
            torch.testing.assert_close(original,counter)
            ce=F.cross_entropy(out,torch.as_tensor(y))
            torch.testing.assert_close(ce,-out.log_softmax(-1)[torch.arange(len(y)),torch.as_tensor(y)].mean())
            q=float(out.reshape(-1,n,v).std(1).mean().detach())
            assert q>0
            checks.append(dict(n=n,v=v,label_check=True,positions=True,loss=float(ce.detach()),query_sd=q))
    table(d/'metrics.csv',checks)
    md=d/'maze';md.mkdir(exist_ok=True)
    mazeR.audit(md)
    done(d,checked=True)


if __name__=='__main__':
    dest,spec=jobargs()
    if spec['kind']=='audit':audit(dest)
    else:run(dest,spec)
