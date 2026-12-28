"""One trained recurrent block, original val inputs and five original seeds."""
from loop27.base import *
from loop27.evalmaze import dataset
from transport_reasoning.filters import binomial_stable
from torch.nn.functional import cosine_similarity as cos
from collections import defaultdict
DEST=Path(os.environ['LINKS'])/'results/20261227_attn_stability'
def matrices(block,x,mask,forced=None):
    b,n,d=x.shape
    q,k,v=block.qkv(block.ln1(x)).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
    if forced is None:forced=((q@k.transpose(-1,-2))/math.sqrt(d//4)).masked_fill(~mask[:,None],-torch.inf).softmax(-1)
    return forced,v
def move(block,x,mask,fixed=None,r=0):
    a,v=matrices(block,x,mask,fixed)
    y=binomial_stable(a,v,r) if r else a@v
    lin=block.out(y.transpose(1,2).reshape_as(x));z=x+lin
    return (z if r else z+block.ff(block.ln2(z))),a,lin
def start(net,x):
    freq=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/32)
    a=x[:,:,4:6,None]*freq
    return net.embedding(x)+torch.cat([a.sin(),a.cos()],-1).reshape(len(x),x.shape[1],128)
def comparisons(A,Y,groups,offset=0):
    diff=A-Y
    tv=diff.abs().sum(-1)*.5
    match=(A.argmax(-1)==Y.argmax(-1)).float()
    rows=[]
    for group in groups:
        w=group[None,:,None,:].float()
        count=w.sum(-1);good=(count>0).float()
        def avg(z):return (((z*w).sum(-1)/count.clamp_min(1))*good).sum(1)
        rel=(((diff.square().sum(-1)*w).sum(-1)/(A.square().sum(-1)*w).sum(-1).clamp_min(1.e-12)).sqrt()*good).sum(1)
        rows.append(torch.stack([avg(tv),avg(match),rel,good.sum().expand_as(rel)],-1))
    return torch.stack(rows,2).double().cpu().numpy()
@torch.no_grad()
def one(seed,side,smoke=False):
    d=DEST/f's{seed}_{side}'
    if (d/'done.json').exists():return
    d.mkdir(exist_ok=True,parents=True)
    net,h=load(R,seed);block=net.blocks[0];ds=dataset(side,'validation')
    count,bs,T=(4,2,4) if smoke else (256,16,64)
    acc=defaultdict(list);pair=defaultdict(float);states=[]
    for idx in range(0,count,bs):
        batch=ds.batch(np.arange(idx,idx+bs),DEV)
        x=start(net,batch['x']);y=batch['y'].bool();mask=batch['mask']
        groups=[torch.ones_like(y),y,~y,torch.arange(y.size(1),device=DEV).expand_as(y)==0]
        # Fixed sparse columns in ascending order, with invalid slots set to zero.
        cols=mask.int().topk(5,-1).indices.sort(-1).values
        cols=cols[:,None].expand(-1,4,-1,-1)
        aseq=[];xs={};seq=[]
        readout=lambda z:net.readout(net.norm(z)).squeeze(-1)
        for t in range(1,T*2+1):
            z,a,linear=move(block,x,mask)
            delta=z-x
            seq.append(torch.stack([cos(x,z,dim=-1).mean(),cos(block.ln1(x),block.ln1(z),dim=-1).mean(),
                 x.norm(dim=-1).mean(),z.norm(dim=-1).mean(),
                 ((delta-linear).flatten(1).norm(dim=1)/delta.flatten(1).norm(dim=1).clamp_min(1e-12)).mean(),
                 cos(delta.flatten(1),linear.flatten(1),dim=1).mean()]))
            x=z;vals=a.gather(-1,cols);aseq.append(vals)
            if t in (1,2,3,4,T//2,T,2*T):xs[t]=(x,a)
            if t in (1,T,2*T):assert torch.equal(torch.zeros_like(a).scatter_(-1,cols,vals),a)
        states.append(torch.stack(seq).cpu().numpy())
        A=torch.stack(aseq)
        np.savez(d/f'heads_{idx:03}.npz',ids=ds.ids[idx:idx+bs],cols=cols[:,0].cpu().numpy().astype(np.uint8),weights=A.cpu().numpy())
        for stop in (T,2*T):
            net.c.recurrent_steps=stop
            assert torch.equal(net(batch).squeeze(-1)>=0,readout(xs[stop][0])>=0)
            for name,a,b in [('adjacent',A[:stop-1],A[1:stop]),('first',A[:1],A[1:stop]),('last',A[:stop-1],A[stop-1:stop])]:
                pair[stop,name]+=comparisons(a,b,groups)
            def score(label,m,z):acc[stop,label,m].append(((readout(z)>=0)==y).all(1).cpu().numpy())
            score('native',stop,xs[stop][0])
            for m in sorted(set([1,2,3,4,stop//2,stop])):
                z,ap=xs[m]
                u=z
                for _ in range(stop-m):u=move(block,u,mask,ap)[0]
                score('freeze',m,u)
                score('transport',m,move(block,z,mask,ap,2*(stop-m))[0] if m<stop else z)
        put(d/'progress.json',dict(completed=idx+bs,total=count))
    common=dict(seed=seed,size=side);rows=[]
    for (stop,label,m),parts in acc.items():
        v=np.concatenate(parts);length=ds.data['length'][:count]
        if m==stop:assert np.array_equal(v,np.concatenate(acc[stop,'native',stop]))
        for bucket,ix in [('all',length>0),('short',length<=8),('long',length>8)]:
            if ix.any():rows.append(dict(common,T=stop,method=label,m=m,bucket=bucket,n=int(ix.sum()),accuracy=100*float(v[ix].mean())))
    table(d/'accuracy.csv',rows)
    table(d/'states.csv',[dict(common,t=i+1,cosine=a,cosine_ln=b,norm_start=c,norm_end=e,nonlinear_ratio=f,cosine_linear=g)
        for i,(a,b,c,e,f,g) in enumerate(np.mean(states,axis=0))])
    data=[]
    for (stop,name),v in pair.items():
        for i,layer in enumerate(v):
            for head,sub in enumerate(layer):
                for group,(tv,hit,rel,n) in zip(['all','path','other','first'],sub):
                    if n:data.append(dict(common,T=stop,head=head,group=group,comparison=name,
                        t1=1 if name=='first' else i+1,t2=stop if name=='last' else i+2,tv=tv/n,hit=hit/n,frobenius=rel/n))
    table(d/'attention.csv',data);put(d/'done.json',dict(sha=h,validation=ds.meta['sha256'],n=count,T=T))
def summarize():
    from PIL import Image,ImageDraw
    tables={}
    for name in ('accuracy','attention','states'):
        rows=[]
        for p in sorted(DEST.glob('s*_*'+'/'+name+'.csv')):rows.extend(csv.DictReader(p.open()))
        table(DEST/(name+'.csv'),rows);tables[name]=rows
    lines=['# Устойчивость R64-one на валидации','','По 256 лабиринтов каждого размера, пять seed. Маски открытых проходов сохранены в разреженном представлении. Метрики состояний и линейной части приведены в states.csv.','',
           'Размер | T | TV после 3 | Совпадение argmax | Решено, % | Фиксация m=2 / 3 | Перенос m=2 / 3','---|---:|---:|---:|---:|---:|---:']
    for side in ('8','12'):
        for T in ('64','128'):
            a=[r for r in tables['attention'] if r['size']==side and r['T']==T and r['group']=='all' and r['comparison']=='adjacent']
            w=[r for r in a if int(r['t1'])>=3]
            def score(kind,m):return np.mean([float(r['accuracy']) for r in tables['accuracy'] if r['size']==side and r['T']==T and r['method']==kind and r['m']==str(m) and r['bucket']=='all'])
            lines.append(f"{side} | {T} | {np.mean([float(r['tv']) for r in w]):.4f} | {np.mean([float(r['hit']) for r in w]):.4f} | {score('native',T):.2f} | {score('freeze',2):.2f} / {score('freeze',3):.2f} | {score('transport',2):.2f} / {score('transport',3):.2f}")
            im=Image.new('RGB',(800,360),'white');draw=ImageDraw.Draw(im)
            draw.text((10,8),f'R64  {side}x{side}   T={T}    blue TV     red argmax match     range 0-1',fill='black')
            for k,color in [('tv','#00779a'),('hit','#ad472d')]:
                draw.line([(40+i*730/int(T),325-280*np.mean([float(r[k]) for r in a if int(r['t1'])==i])) for i in range(1,int(T))],fill=color,width=3)
            draw.text((40,333),'1',fill='black');draw.text((750,333),T,fill='black')
            im.save(DEST/f'R64_{side}_{T}.png')
    txt(DEST/'REPORT_ATTN_STABILITY_20261227_RU.md','\n'.join(lines))
if __name__=='__main__':
    for s in S:
        for side in [8,12]:one(s,side)
    summarize()
