"""CPU diagnostics; signed fitted and OV scores are reported separately from probabilities."""
from small22 import *
def operators(b):
    h=b.h
    v=b.v.weight.reshape(4,h,-1).repeat_interleave(2,dim=0)
    out=b.o.weight.T.reshape(-1,8,h).permute(1,2,0)
    ov=v.transpose(-2,-1)@out
    z=torch.linalg.matrix_norm(ov)
    return torch.linalg.matrix_norm(ov[:,None]@ov[None,:])/(z[:,None]*z[None,:]).clamp_min(1e-20)
def onehot(x,n):return F.one_hot((x-16).clamp(0,n-1).long(),n).float()*((x>=16)&(x<16+n)).unsqueeze(-1)
def route(seq,task,d):
    q=len(seq)-2 if task=='vt' else len(seq)-d-2
    fact=seq[:q-1];start=int(np.flatnonzero(fact)[0])
    idx={(int(seq[i]),int(seq[i+1])):i+2 for i in range(start,q-1,4)}
    word=[3]*d if task=='vt' else list(seq[q+1:-1])
    path=[q]
    for r in word+[2]:path.append(idx[int(seq[path[-1]]),int(r)])
    return path
def compute(m,task,dep,x,layer):
    count=CLASSES[task]
    if m.cfg.get('padding')=='compact':
        x=x[:,int((x[0]!=0).long().argmax()):]
    routes=np.asarray([route(a,task,dep) for a in x.numpy()])
    q=int(routes[0,0]);obs={}
    def watch(i,b,a,t):
        if i==layer:obs.update(a=a,b=b,t=t)
    m(x,r=1,observe=watch)
    a=obs['a'];b=obs['b'];n=len(x);p=torch.arange(n);v=onehot(x,count)
    r=a[:,:,q];row=[];z=r
    for _ in range(8):
        row.append(z@v)
        z=(z.unsqueeze(2)@a).squeeze(2)
    feats=torch.stack(row,-1)
    oracle=torch.zeros_like(x,dtype=torch.float);oracle[:,q]=1
    for i in range(dep+1):
        chosen=a[p,:,routes[:,i],routes[:,i+1]].argmax(1)
        oracle=(oracle[:,None]@a[p,chosen]).squeeze(1)
    oracle=(oracle[:,None]@v).squeeze(1)
    # Read a scalar W_OV response per colour using a normalized colour embedding basis.
    proj=F.normalize(m.emb.weight[16:16+count],dim=1)
    def step(z):return b.o(merge(a@b.values(z)))
    ov=poly(step,v@proj,8)[:,q]@proj.T
    col=a[:,:,:,q]
    ab=torch.einsum('bgij,bhj->bghi',a,col)
    ba=ab.transpose(1,2)
    denom=ab.norm(dim=-1)
    comm=(ab-ba).norm(dim=-1)/denom.clamp_min(1e-20)
    return feats,ov,oracle,comm,denom
@torch.no_grad()
def main(cfg,dest):
    torch.set_num_threads(2)
    src=Path(cfg['parent']);j=read(src/'spec.json');task=j['task'];n=CLASSES[task]
    m=getnet(j,'cpu');m.load_state_dict(torch.load(src/'model.pt',map_location='cpu',weights_only=True));m.eval()
    matrix=[];gap=[];cc=[];t=time.monotonic()
    for layer in (2,3):
        op=operators(m.blocks[layer])
        for g in range(8):
            for h in range(8):matrix.append(dict(block=layer+1,g=g+1,h=h+1,C=float(op[g,h])))
        def get(d,split,order):
            # The fit set is drawn from actual training batches at this depth.
            if split=='train':
                candidates=[]
                bounds=read(src/'done.json')['bounds']
                for i in range(min(1800,j['steps'])):
                    phase=sum(i>=k for k in bounds)
                    rng=random.Random(j['seed']*10**8+i)
                    if phase==0 and rng.randint(1,2)==d:
                        data=train_batch(j,i,phase,j['seed'])
                        candidates.append((data[0][:4],data[1][:4]))
                    if len(candidates)==4:break
                assert len(candidates)==4
                x,y=map(np.concatenate,zip(*candidates))
            else:x,y,_,_=validation(task,d,order,16,j['length'],9)
            # Retain exact positions and all columns from the checkpoint input.
            vals=[compute(m,task,d,torch.from_numpy(x[i:i+2]),layer) for i in range(0,len(x),2)]
            feat,ov,oracle,comm,denom=[torch.cat(items) for items in zip(*vals)]
            return feat,ov,oracle,comm,denom,torch.from_numpy(y[:,0])
        train=[get(d,'train','direct') for d in (1,2)]
        design=torch.cat([v[0] for v in train]).double()
        gold=F.one_hot(torch.cat([v[-1] for v in train]),n).reshape(-1,1).double()
        fits=[]
        for h in range(8):
            inp=design[:,h].reshape(-1,8)
            coef=torch.linalg.lstsq(inp,gold,driver='gelsd',rcond=1e-6).solution
            fits.append((float((inp@coef-gold).square().mean()),h,coef))
        _,best,coef=min(fits,key=lambda a:a[0])
        for d in (2,4,8,12):
            for order in ('direct','shuffle'):
                feat,ov,oracle,comm,denom,y=get(d,'dev',order)
                for g in range(8):
                    for h in range(8):
                        mask=denom[:,g,h]>1.e-20
                        cc.append(dict(block=layer+1,depth=d,order=order,g=g+1,h=h+1,defined=int(mask.sum()),ratio=float(comm[mask,g,h].mean()) if mask.any() else None))
                for label,pred in [('least_squares',(feat[:,best].double()@coef).squeeze(-1)),('OV',ov),('oracle_heads',oracle)]:
                    gap.append(dict(block=layer+1,depth=d,order=order,mode=label,n=len(y),head=best+1 if label=='least_squares' else None,
                        mean_signed_score=float(pred[torch.arange(len(y)),y].mean()),softmax_mass=float(pred.softmax(-1)[torch.arange(len(y)),y].mean())))
                table(dest/'gap.csv',gap)
    table(dest/'commutator.csv',cc);table(dest/'C.csv',matrix);put(dest/'done.json',dict(seconds=time.monotonic()-t,rows=len(gap)))
if __name__=='__main__':main(state(),output())
