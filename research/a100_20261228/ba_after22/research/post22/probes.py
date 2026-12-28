from core import *
@torch.no_grad()
def work(dest,c):
    seed=c.get('seed',11)
    path=folder('A4_new' if seed==11 else 'D_train_'+str(seed))
    m,data,_=load('new',seed,checkpoint=NEW if seed==11 else path)
    lookup=np.full(max(data.name)+1,-1,dtype=np.int64);lookup[data.name]=np.arange(544)
    def targets(row,ind):
        z=row['chain'][ind,2:10]
        return torch.tensor(lookup[np.take_along_axis(row['x'][ind],z,axis=1)],device='cuda')
    # New disjoint training graphs, one question per graph, four depths.
    features=[];ys=[];hidden={}
    def capture(i):
        def hook(m,inp,out):
            t=out[0] if isinstance(out,tuple) else out
            hidden[i]=t[:,X.q].detach().clone()
        return hook
    for i,block in enumerate(m.model.layers):block.register_forward_hook(capture(i))
    for part in range(8):
        f=dest/f'train{part}.pt'
        if not f.exists():
            feats=[];labels=[]
            for d in (8,12,16,32):
                row=pack(data,d,900000000+part*100000)
                for j in range(0,128,16):
                    ind=np.arange(j,j+16)
                    transfer.scores(m,data,prep(row,ind))
                    feats.append(torch.stack([hidden[i] for i in range(24)],dim=1).cpu())
                    labels.append(targets(row,ind).cpu())
            save(f,(torch.cat(feats),torch.cat(labels)))
        h,y=torch.load(f,weights_only=True);features.append(h);ys.append(y)
        put(dest/'progress.json',dict(train_shard=part+1))
    features=torch.cat(features);y=torch.cat(ys).cuda();assert y.min()>=0
    onehot=F.one_hot(y,544).view(len(y),-1).float()
    dev=[]
    for d in (8,12,16,32):
        row=pack(data,d)
        for i,o in enumerate(['direct','shuffle']):
            feat=torch.load(path/f'probe{d}_{o}.pt',weights_only=True)
            dev.append((d,o,feat,targets(row,np.arange(i,512,2))))
    rows=[]
    for layer in range(24):
        x=features[:,layer].cuda().float()
        mu=x.mean(0);sd=x.std(0).clamp_min(1e-5);x=(x-mu)/sd
        # Fixed ridge fit with no validation hyperparameter selection.
        A=x.T@x;A.diagonal().add_(.1*len(x))
        w=torch.linalg.solve(A,x.T@onehot)
        for d,o,h,l in dev:
            scores=((h[:,layer].cuda().float()-mu)/sd)@w+onehot.mean(0)
            preds=scores.reshape(len(l),8,544).argmax(-1)
            for k,acc in enumerate((preds==l).float().mean(0).tolist(),1):
                rows.append(dict(layer=layer,full=layer%4==3,k=k,depth=d,order=o,accuracy=acc))
        table(dest/'probe.csv',rows)
    for o in ['direct','shuffle']:
        table(dest/(o+'.csv'),[dict(layer=i,full=i%4==3,**{'k'+str(k):statistics.mean(z['accuracy'] for z in rows if z['layer']==i and z['k']==k and z['order']==o) for k in range(1,9)}) for i in range(24)])
    finish(dest,ntrain=len(y),layers=24)
if __name__=='__main__':work(*args())
