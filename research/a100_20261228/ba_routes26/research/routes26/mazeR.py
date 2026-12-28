from baseR import *
from maze26 import source26 as prior_source,run_maze,get,summarize,Net
from graph import tree_maze,path_label,topology_id
from maze import encode
from soft22 import layer_cost
import numpy as np,torch
from torch.nn import functional as F
from functools import lru_cache

@lru_cache(None)
def source26(name):
    if name not in ('val12','val16'):return prior_source(name)
    size=int(name[3:]);n=size**2
    f=RUN/(name+'.npz')
    if not f.exists():
        g=np.random.default_rng(2026122600+size)
        seen={topology_id(a,12)for a in prior_source('dev12')[1]} if size==12 else set()
        xs=[];aa=[];ys=[]
        while len(xs)<1000:
            adj=tree_maze(size,g);key=topology_id(adj,size)
            if key in seen:continue
            seen.add(key)
            s,t=map(int,g.choice(n,2,replace=False))
            x=encode(adj,g.permutation(n),s,t)[0]
            xs.append(x);aa.append(adj);ys.append(path_label(adj,s,t))
        with f.with_suffix('.partial').open('wb')as out:np.savez_compressed(out,x=xs,a=aa,y=ys)
        f.with_suffix('.partial').replace(f)
    with np.load(f) as z:return z['x'],z['a'],z['y']

def shuffle_graph(a,g):
    # A permutation inside degree classes keeps every vertex degree, symmetry and connectivity.
    deg=a.sum(-1);idx=np.argsort(np.argsort(deg,axis=1,kind='stable'),axis=1,kind='stable')
    p=np.take_along_axis(np.argsort(deg+g.random(deg.shape),axis=1),idx,axis=1)
    return a[np.arange(len(a))[:,None,None],p[:,:,None],p[:,None,:]]
def prepare(name,ids,rename,extend,mask,nonce,device):
    raw,graph,labels=source26(name)
    x=raw[ids].copy();a=graph[ids];y=labels[ids];n=a.shape[-1];b=len(x)
    src=x[:,5:4+8*n:8].copy()-128
    known=(x[:,[1,3]]<272).all(axis=1)
    if rename:
        rng=np.random.default_rng(nonce)
        mapping=np.argsort(rng.random((b,max(n,144))),axis=1)[:,:n].astype(np.int32)+128
        if rename=='novel':
            assert n==64
            mapping=np.argsort(rng.random((b,80)),axis=1)[:,:64].astype(np.int32)+192
        ii,jj=np.nonzero(x>=128)
        x[ii,jj]=mapping[ii,x[ii,jj]-128]
        known=(x[:,[1,3]]<272).all(axis=1)
    if mask=='random':a=shuffle_graph(a,np.random.default_rng(nonce+887))
    if extend:
        assert n==64
        x=np.concatenate((x[:,:-n-1],np.zeros((b,720),dtype=x.dtype),x[:,-n-1:]),axis=1)
    return dict(x=torch.as_tensor(x,device=device),a=torch.as_tensor(a,device=device),src=torch.as_tensor(src,device=device,dtype=torch.long),pad=extend,y=torch.as_tensor(y,device=device,dtype=torch.long),known=known)
class Model(Net):
    def forward(self,b,r):
        x=b['x'];a=b['a'];n=a.size(-1);B,N=x.shape
        pos=self.pos.weight[:581]
        if N!=581:pos=F.interpolate(pos.T[None],size=N,mode='linear',align_corners=True)[0].T
        z=self.emb(x)+pos;mask=None
        if self.task=='masked' or b['pad']:
            mask=torch.ones(B,1,N,N,device=x.device,dtype=torch.bool)
            if b['pad']:mask[:,:,:,4+8*n:-(n+1)]=False
            if self.task=='masked':
                src=b['src'];end=slice(11,4+8*n,8)
                cross=a.gather(2,src[:,None].expand(-1,n,-1))
                mask[:,0,-n:,-n:]=a;mask[:,0,-n:,end]=cross
                mask[:,0,end,-n:]=cross.transpose(1,2)
                mask[:,0,end,end]=cross.gather(1,src[:,:,None].expand(-1,-1,n))
        opt=dict(observe=None,r=r,mask=mask,causal=False,triangle=None,aux=[],valid=N)
        for k in ([0,1]+[2,3]*self.cfg["loops"] if self.cfg["method"]=="L" else list(range(len(self.blocks)))):
            z=self.blocks[k](z,opt,k)
        return self.head(self.norm(z[:,-n:])).float()

def build(mask,method,device,loops=1):
    d=256;n=581
    extra=round(30*n*n*d/layer_cost(d,n)) if method=='V0+' else 0
    return Model(dict(task='free' if mask=='free' else 'masked',length=n,blocks=4+extra,
                      method='V0' if extra else method,dim=d,loops=loops)).to(device)
def getgroups(y,known):
    length=y.sum(1)-1
    return [('all',length>=0),('le4',length<=4),('short',length<=8),('long',length>8),('known',known),('novel',~known)]
@torch.no_grad()
def val(d,m,mask,split,r,device,cap=1000,store=True):
    m.eval();pp=[];yy=[];seen=[];hashed='0'*64
    bs=4 if split=='val16' else 16
    if os.getenv('TRY')=='2':bs//=2
    for j in range(0,cap,bs):
        ids=np.arange(j,min(cap,j+bs))
        # Independent renamings fixed by example number across checkpoints and methods.
        examples=[prepare(split,np.array([i]),'mix',False,mask,1800000+int(i),'cpu')for i in ids]
        b={k:torch.cat([ex[k]for ex in examples]).to(device)for k in ('x','a','src','y')}
        b['pad']=False
        q,loss=get(m,b,r);assert torch.isfinite(loss)
        pp.append(q.argmax(-1).cpu().numpy());yy.append(b['y'].cpu().numpy())
        seen.extend([ex['known'][0]for ex in examples])
        for ex in examples:hashed=digest(bytes.fromhex(hashed),ex['x'].numpy(),ex['y'].numpy())
    pred,y,known=np.concatenate(pp),np.concatenate(yy),np.asarray(seen)
    if store:np.savez_compressed(d/f'{split}_r{r}.npz',pred=pred.astype('uint8'),gold=y.astype('uint8'),known=known)
    return [dict(split=split,group=key,r=r,hash=hashed,**summarize(pred,y,f))for key,f in getgroups(y,known)if f.any()]

def legacy(d,c):
    tag='2_reuse_'+c['mask']+'_'+c['method']+'_'+str(c['seed'])
    saved=PREVIOUS/'results'/tag
    if not read(saved/'done.json') or not (saved/'best/dev8_orig_0_r1.npz' if c['method']=='V0' else saved/'best/dev8_orig_0_r16.npz').exists():
        saved=d/'recalculated';saved.mkdir(exist_ok=True)
        run_maze(saved,dict(**c,old=True))
    out=[]
    for f in sorted((saved/'best').glob('*.npz')):
        if f.stem.startswith('new'):continue
        with np.load(f) as z:
            pred,y,known=z['pred'],z['gold'],z['known']
            for name,flag in getgroups(y,known):
                if flag.any():out.append(dict(condition=f.stem,group=name,**summarize(pred,y,flag)))
    assert any(z['condition'].startswith('dev12_orig') for z in out)
    assert any(z['condition'].startswith('dev8_novel') for z in out)
    table(d/'metrics.csv',out);done(d,cells=len(out),source=tag)

def tick(device):
    if device=='cuda':torch.cuda.synchronize()
    return time.monotonic()
def update(m,b,r,opt):
    m.train();opt.zero_grad(set_to_none=True)
    _,loss=get(m,b,r);loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    return loss

def speed(d,device='cuda',smoke=False):
    runs=[];mask='masked';n=581
    for method,loops in [('B-lin',1),('V0+',1)]+[('L',l)for l in (1,2,3,4,5,6,8,10,12)]:
        torch.manual_seed(11);m=build(mask,method,device,loops)
        opt=torch.optim.AdamW(m.parameters(),lr=.0003)
        b=prepare('train',np.arange(2 if smoke else 32),'mix',False,mask,201006,device)
        times=[]
        for i in range(2 if smoke else 300):
            start=tick(device);update(m,b,16 if method=='B-lin' else 1,opt);times.append(tick(device)-start)
        cost=layer_cost(256,n)*(2+2*loops if method=='L' else len(m.blocks))+(30*n*n*256 if method=='B-lin' else 0)
        t=times[-1] if smoke else timing(times)
        runs.append(dict(method=method,loops=loops,blocks=len(m.blocks),median_s=t,flops=2*cost))
        table(d/'metrics.csv',runs);pulse(d,**runs[-1])
        if method=='L' and t>=runs[0]['median_s']:break
    nearest=min(runs[2:],key=lambda z:abs(z['median_s']-runs[0]['median_s']))
    done(d,loops=nearest['loops'],relative_time=nearest['median_s']/runs[0]['median_s'],relative_flops=runs[1]['flops']/runs[0]['flops'])

def audit(d,device='cpu'):
    import mazejob
    torch.manual_seed(11);m=build('masked','V0',device)
    ref=mazejob.Text(m.cfg).to(device);ref.load_state_dict(m.state_dict())
    a=prepare('dev8',np.arange(8),False,False,'masked',88,device)
    with torch.no_grad():torch.testing.assert_close(m(a,1),ref(dict(x=a['x'],mask=a['a']),1))
    # Compare changing a goal against consistently renaming the whole graph.
    raw,adj,y=source26('dev8')
    distances=y.sum(1)-1
    short=np.flatnonzero(distances<=4)
    if not len(short):raise ValueError('no short paths')
    x=prepare('dev8',short[:8],'mix',False,'masked',417,device)
    alt=dict(x);alt['x']=x['x'].clone();alt['x'][:,3]=x['x'][:,1]
    with torch.no_grad():
        sensitivity=(m(x,1)-m(alt,1)).abs().mean().item()
    assert sensitivity>0
    put(d/'short_check.json',dict(n=len(short),change=sensitivity))
    checks=[]
    for split in ('train','dev8','val12','val16'):
        b=prepare(split,np.arange(64),'mix',False,'masked',991,'cpu')
        for x,adj,src,y in zip(*(b[k].numpy() for k in ('x','a','src','y'))):
            n=len(y);lookup={a:i for i,a in enumerate(x[-n:])};assert len(lookup)==n
            assert np.array_equal(path_label(adj,lookup[x[1]],lookup[x[3]]),y)
            for cell,row in zip(src,x[4:4+8*n].reshape(-1,8)):
                assert lookup[row[1]]==cell
                assert {lookup[a]for a in row[3:7]if a}==set(np.flatnonzero(adj[cell]))-{cell}
        checks.append(dict(split=split,checked=64,length=x.size,consistent=True))
    table(d/'metrics.csv',checks);done(d,verified=True)
def train(d,c,device='cuda',smoke=False):
    torch.set_num_threads(2);seed=c['seed'];mask=c['mask'];method=c['method']
    torch.manual_seed(seed);m=build(mask,method,device,c.get('loops',1))
    init=digest(*(p.detach().cpu().numpy()for p in m.parameters()))
    steps=c['steps'];r=16 if method=='B-lin' else 1
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    ck=d/'resume.pt';file=d/'model.pt';trace=[];times=[];start=beststep=0;best=-1.;stream='0'*64
    if ck.exists():
        z=torch.load(ck,map_location=device,weights_only=False)
        m.load_state_dict(z['net']);opt.load_state_dict(z['opt'])
        trace,times,start,stream,best,beststep=z['meta']
    ids=np.random.default_rng(seed+220012).integers(0,10000,(steps,2 if smoke else 32))
    cap=4 if smoke else 1000
    for i in range(start,steps):
        b=prepare('train',ids[i],'mix',False,mask,100000*seed+i,device)
        stream=digest(bytes.fromhex(stream),ids[i],b['x'].cpu().numpy())
        f=(i+1)/steps
        opt.param_groups[0]['lr']=.0003*(min(1.,f/.05)if f<.05 else .5*(1+math.cos(math.pi*(f-.05)/.95)))
        t=tick(device);loss=update(m,b,r,opt);times.append(tick(device)-t)
        j=i+1
        if j==1 or j%200==0:pulse(d,step=j,loss=float(loss.detach()))
        if j%1000==0 or j==steps:
            z=val(d,m,mask,'dev8',r,device,cap,False)[0]
            trace.append(dict(step=j,**z));table(d/'trace.csv',trace)
            if z['exact']>best:
                best=z['exact'];beststep=j;save(file,m.state_dict())
            save(ck,dict(net=m.state_dict(),opt=opt.state_dict(),meta=(trace,times,j,stream,best,beststep)))
    m.load_state_dict(torch.load(file,map_location=device,weights_only=True))
    grid=[16,32,64] if method=='B-lin' else [1]
    obs=[]
    for rr in grid:obs.extend(val(d,m,mask,'dev8',rr,device,cap))
    picked=max((z['exact'],-z['r'])for z in obs if z['group']=='all')
    put(d/'choice.json',dict(r=-picked[1],step=beststep))
    for split in ['val12','val16']:
        for rr in grid:
            obs.extend(val(d,m,mask,split,rr,device,cap));table(d/'metrics.csv',obs)
            pulse(d,split=split,r=rr)
    short=next((v['exact']for v in obs if v['group']=='le4' and v['split']=='dev8' and v['r']==r),None)
    done(d,init=init,stream=stream,steps=steps,le4=short,beststep=beststep,r=-picked[1],
        median_s=timing(times),seconds=sum(times),blocks=len(m.blocks))
if __name__=='__main__':
    d,c=jobargs()
    if c['kind']=='legacy':legacy(d,c)
    elif c['kind']=='speed':speed(d)
    elif c['kind']=='audit':audit(d)
    else:train(d,c)
