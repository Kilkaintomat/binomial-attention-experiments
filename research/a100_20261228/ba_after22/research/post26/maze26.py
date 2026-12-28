from common26 import *
import torch,numpy as np
from torch.nn import functional as F
from functools import lru_cache
import mazejob as old
from graph import tree_maze,path_label,topology_id
from maze import encode
from soft22 import Net
from train import schedule

@lru_cache(None)
def source26(name):
    if name=='new8':
        f=OUT/'fresh8.npz'
        if not f.exists():
            seen=set()
            for phase in ['train','dev8']:
                for a in source26(phase)[1]:seen.add(topology_id(a,8))
            rng=np.random.default_rng(2026122608);xs=[];aa=[];ys=[]
            while len(xs)<1000:
                a=tree_maze(8,rng);ident=topology_id(a,8)
                if ident in seen:continue
                seen.add(ident);s,t=map(int,rng.choice(64,2,replace=False))
                x=encode(a,np.arange(64),s,t)[0]
                xs.append(x);aa.append(a);ys.append(path_label(a,s,t))
            with f.with_suffix('.partial').open('wb') as h:np.savez_compressed(h,text=xs,read=aa,y=ys)
            f.with_suffix('.partial').replace(f)
        with np.load(f) as z:return z['text'],z['read'],z['y']
    if name=='dev12':return old.dev12()
    return old.data22.mazes(name)
def shuffle_graph(a,g):
    # A permutation inside degree classes keeps every vertex degree, symmetry and connectivity.
    deg=a.sum(-1);idx=np.argsort(np.argsort(deg,axis=1,kind='stable'),axis=1,kind='stable')
    p=np.take_along_axis(np.argsort(deg+g.random(deg.shape),axis=1),idx,axis=1)
    return a[np.arange(len(a))[:,None,None],p[:,:,None],p[:,None,:]]
def prepare(name,ids,rename,extend,mask,nonce,device):
    raw,graph,labels=source26(name)
    x=raw[ids].copy();a=graph[ids];y=labels[ids];n=a.shape[-1];b=len(x)
    src=x[:,5:4+8*n:8].copy()-128
    known=(x[:,[1,3]]<192).all(axis=1)
    if rename:
        rng=np.random.default_rng(nonce)
        mapping=np.argsort(rng.random((b,144)),axis=1)[:,:n].astype(np.int32)+128
        if rename=='novel':
            assert n==64
            mapping=np.argsort(rng.random((b,80)),axis=1)[:,:64].astype(np.int32)+192
        ii,jj=np.nonzero(x>=128)
        x[ii,jj]=mapping[ii,x[ii,jj]-128]
        known=(x[:,[1,3]]<192).all(axis=1)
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
        for k in ([0,1,2,3,2,3] if self.cfg['method']=='L' else [0,1,2,3]):
            z=self.blocks[k](z,opt,k)
        return self.head(self.norm(z[:,-n:])).float()
def net26(mask,method,device):
    return Model(dict(task='free' if mask=='free' else 'masked',length=581,method=method,blocks=4,dim=256)).to(device)
def get(m,b,r):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=b['x'].is_cuda):
        logits=m(b,r)
    loss=F.cross_entropy(logits.transpose(1,2),b['y'],weight=logits.new_tensor([1.,2.624768496230807]))
    return logits,loss
def summarize(pred,truth,flag):
    p=pred[flag].astype(bool);y=truth[flag].astype(bool)
    tp=(p&y).sum();fp=(p&~y).sum();fn=(~p&y).sum()
    return dict(n=len(p),exact=float(np.mean((p==y).all(1))),precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),f1=float(2*tp/max(2*tp+fn+fp,1)),extra=float(fp/len(p)),missed=float(fn/len(p)))
@torch.no_grad()
def validate(m,mask,split,rename,extend,r,device,bs,cap,folder=None):
    m.eval();pp=[];yy=[];seen=[];ls=0.
    title=f'{split}_{rename or "orig"}_{int(extend)}_r{r}'
    for j in range(0,cap,bs):
        ids=np.arange(j,min(cap,j+bs))
        # Evaluation mapping is invariant to inference batch size.
        b=prepare(split,ids,False,extend,'true',0,device)
        if rename or mask=='random':
            z=[prepare(split,np.array([i]),rename,extend,mask,714000+int(i), 'cpu')for i in ids]
            for k in ['x','a']:b[k]=torch.cat([v[k]for v in z]).to(device)
            b['known']=np.concatenate([v['known']for v in z])
        q,loss=get(m,b,r);ls+=loss.item()*len(ids)
        pp.append(q.argmax(-1).cpu().numpy());yy.append(b['y'].cpu().numpy());seen.append(b['known'])
    pred,truth,known=map(np.concatenate,(pp,yy,seen));length=truth.sum(1)-1
    assert math.isfinite(ls)
    if folder:
        np.savez_compressed(folder/(title+'.npz'),pred=pred.astype('uint8'),gold=truth.astype('uint8'),known=known)
    rows=[]
    for group,f in [('all',length>=0),('short',length<=8),('long',length>8),('known',known),('unseen',~known),('short_known',known&(length<=8))]:
        if f.any():rows.append(dict(condition=title,group=group,loss_all=ls/cap,**summarize(pred,truth,f)))
    return rows
def run_maze(d,c,device='cuda',smoke=False):
    torch.manual_seed(c['seed']);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seed=c['seed'];mask=c['mask'];method=c['method'];oldweights=c['old']
    m=net26(mask,method,device)
    init=digest(*(p.detach().cpu().numpy()for p in m.parameters()))
    cap=4 if smoke else 1000;batch=2 if smoke else 32;bs=2 if smoke else (16 if os.getenv('TRY')=='1' else 8)
    r=16 if method=='B-lin' else 1
    run_time=0.;stream='0'*64;trace=[];step=0;beststep=0
    best=(-1.,-1e9);budget=c.get('budget',0)
    if oldweights:
        prev=Path('results')/f'20261222_G_{mask}_{method}_{seed}'
        file=prev/'model.pt'
        assert init==read(prev/'done.json')['init']
    else:
        file=d/'model.pt';ck=d/'resume.pt'
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        if ck.exists():
            state=torch.load(ck,map_location=device,weights_only=False)
            m.load_state_dict(state['model']);opt.load_state_dict(state['optim'])
            step,stream,run_time,trace,best,beststep=state['state']
        steps=2 if smoke else (120000 if budget else 12000)
        data_ids=np.random.default_rng(seed+987123).integers(0,10000,(steps,batch))
        source26('train')
        while step<steps and (not budget or run_time<budget):
            m.train();t=time.monotonic();seq=data_ids[step]
            b=prepare('train',seq,'mix',False,mask,500000*seed+step,device)
            stream=digest(bytes.fromhex(stream),seq,b['x'].cpu().numpy())
            progress=min(1.,run_time/budget) if budget else step/steps
            opt.param_groups[0]['lr']=.0003*min(1.,(progress+1./12000)/.05) if progress<.05 else .0003*.5*(1+math.cos(math.pi*(progress-.05)/.95))
            opt.zero_grad(set_to_none=True)
            _,loss=get(m,b,r)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            value=loss.item()
            if device=='cuda':torch.cuda.synchronize()
            run_time+=time.monotonic()-t;step+=1
            if step%100==0 or step==1:report26(d,step=step,seconds=run_time,loss=value)
            islast=step==steps or (budget and run_time>=budget)
            if step%1000==0 or islast:
                # Match selection opportunities for time-matched controls using final checkpoint below.
                ev=validate(m,mask,'dev8','mix',False,r,device,bs,cap)[0]
                trace.append(dict(step=step,seconds=run_time,**ev));table(d/'trace.csv',trace)
                rank=(ev['exact'],-ev['loss_all'])
                if rank>best:
                    best=rank;beststep=step;save(file,m.state_dict())
                save(ck,dict(model=m.state_dict(),optim=opt.state_dict(),state=(step,stream,run_time,trace,best,beststep)))
        if not step:raise RuntimeError('missing train')
    conf=[('dev8',False,False),('dev8','mix',False),('dev8',False,True),('dev8','mix',True),('dev12',False,False)]
    if not smoke:conf.extend([('dev8','novel',False),('new8','mix',False),('dev12','mix',False)])
    rows=[]
    for point in (['best'] if oldweights else ['last','best']):
        if point=='best':m.load_state_dict(torch.load(file,map_location=device,weights_only=True))
        for split,rename,pad in conf:
            if point=='last' and (pad or not rename or rename=='novel'):continue
            for power in ([16,32] if r==16 and (split=='dev12' or (split=='dev8' and rename=='mix' and not pad)) and point=='best' else [r]):
                out=d/point;out.mkdir(exist_ok=True)
                vs=validate(m,mask,split,rename,pad,power,device,bs,cap,out)
                rows.extend(dict(point=point,**a)for a in vs)
                table(d/'metrics.csv',rows)
                report26(d,point=point,condition=vs[0]['condition'],exact=vs[0]['exact'],f1=vs[0]['f1'])
    result=next(t for t in rows if t['condition']==f'dev8_mix_0_r{r}' and t['group']=='short' and t['point']=='best') if not smoke else rows[0]
    finish26(d,seed=seed,mask=mask,method=method,init=init,stream=stream,train_seconds=run_time,steps=step,beststep=beststep,short8=result['exact'])
if __name__=='__main__':run_maze(*task())
