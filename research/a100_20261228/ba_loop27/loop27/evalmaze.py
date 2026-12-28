from .base import *
BUCKETS=['all','1–4','5–8','9–16','17–32','33–64','65+']
@functools.lru_cache(maxsize=6)
def dataset(side,split):
    return MazeSet(split+str(side),A if split=='confirm' else V/'data')
def summary(ds,pred):
    y=ds.y.astype(bool);pred=pred.astype(bool)
    assert pred.shape==y.shape
    exact=(pred==y).all(1)
    groups=np.digitize(ds.data['length'],[5,9,17,33,65])
    out=[]
    for i,k in enumerate(BUCKETS):
        mask=(groups==i-1) if i else np.ones(len(ds),bool)
        z=pred[mask];w=y[mask]
        f1=2*int((z&w).sum())/max(1,int(z.sum()+w.sum()))
        out.append(dict(bucket=k,n=int(mask.sum()),solved=100*float(exact[mask].mean()) if mask.any() else None,
                        f1=100*f1 if mask.any() else None))
    return out
def key(t,r,sc,ad):
    return f'T{t}_r{r}_sc{int(sc)}_alpha{int(ad)}'
def reuse(m,s,ds,h,r,sc,ad):
    p=V/'predictions'/m/f'seed_{s}'/f'dfs{ds.size}_r{r}.npz'
    if m not in (F,M) or s not in S or not p.exists() or ds.meta['split']!='validation':return
    with np.load(p) as z:
        assert z['checkpoint'].item()==h and z['dataset'].item()==ds.meta['sha256']
        assert z['horizon'].item()==r and z['method'].item()==m and z['size'].item()==ds.size
        variant='+'.join(k for k,b in [('scale_coordinates',sc),('size_alpha',ad)] if b) or 'native'
        return np.unpackbits(z['native'][z['variants'].tolist().index(variant)],axis=1,count=ds.n)
@torch.inference_mode()
def evaluate(m,s,ds,model,h,params,tag=None):
    t,r,sc,ad=params;k=key(*params);tag=tag or m
    d=OUT/'predictions'/tag/str(s)/ds.name
    dest=d/(k+'.json');maskfile=d/(k+'.npz')
    if dest.exists():
        info=read(dest)
        assert info['mask_sha']==sha(maskfile) and info['weight_sha']==h and info['data_sha']==ds.meta['sha256']
        return info
    pred=reuse(m,s,ds,h,r,sc,ad) if tag==m else None
    archived=pred is not None
    alpha=.15*8/ds.size if ad else .15
    if not archived:
        adjust(model,m,t,r,alpha)
        masks=[]
        for i in range(0,len(ds),64):
            batch=ds.batch(np.arange(i,min(i+64,len(ds))),DEV)
            if sc:batch['x'][:,:,4:6]*=7/(ds.size-1)
            y=model(batch).squeeze(-1)
            if not torch.isfinite(y).all():raise FloatingPointError((m,s,k,ds.name))
            masks.append((y>=0).cpu().numpy())
        pred=np.concatenate(masks)
    d.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(maskfile,ids=ds.ids,masks=np.packbits(pred,axis=1))
    info=dict(model=tag,seed=s,dataset=ds.name,size=ds.size,setting=k,T=t,r=r,reach=t*r,scale=sc,
              alpha=alpha if m==M else None,weight_sha=h,data_sha=ds.meta['sha256'],mask_sha=sha(maskfile),
              archive=archived,params=model.parameter_count(),metrics=summary(ds,pred))
    put(dest,info)
    return info
def export():
    rows=[];buckets=[]
    for p in sorted((OUT/'predictions').glob('*/*/*/*.json')):
        z=read(p);metrics=z.pop('metrics')
        rows.append(dict(z,**metrics[0]))
        buckets.extend(dict(z,**w) for w in metrics[1:])
    table(OUT/'maze_per_seed.csv',rows);table(OUT/'maze_by_length.csv',buckets)
    return rows
def run_group(label,records):
    selected={}
    # One common validation choice across seeds per family and size, frozen before confirmation.
    for model_key,model,weights in records:
        for size in (8,12,16):
            vals={}
            for s,path in weights.items():
                net,h=load(model,s,path)
                before=trainable_hash(net)
                for params in grid(model,size):
                    res=evaluate(model,s,dataset(size,'validation'),net,h,params,model_key)
                    vals.setdefault(res['setting'],[]).append(res['metrics'][0])
                assert trainable_hash(net)==before
            ranks={k:[float(np.mean([m[col] for m in entries])) for col in ('solved','f1')] for k,entries in vals.items()}
            selected[f'{model_key}/{size}']=dict(choice=max(ranks,key=ranks.get),scores=ranks,seeds=list(weights))
            print('validation',label,model_key,size,flush=True)
    f=OUT/f'selection_{label}.json'
    if f.exists():assert read(f)==selected
    else:put(f,selected)
    for model_key,model,weights in records:
        for size in (12,16):
            for s,path in weights.items():
                net,h=load(model,s,path)
                before=trainable_hash(net)
                for params in grid(model,size):
                    evaluate(model,s,dataset(size,'confirm'),net,h,params,model_key)
                assert trainable_hash(net)==before
                print('confirm',label,model_key,size,s,flush=True)
    export()
def budget():
    rows=[]
    for s in S:
        f,r=([json.loads(l) for l in (A/f'{m}_{s}.jsonl').read_text().splitlines()] for m in (F,R))
        cap=f[-1]['training_seconds']; rr=[item for item in r if item['training_seconds']<=cap]
        win=lambda z:max(z,key=lambda item:(item['solved_rate'],-item['loss']))
        rows.append(dict(seed=s,F4_seconds=cap,R64_seconds=r[-1]['training_seconds'],R64_best_step=win(rr)['step'],
                  R64_best_seconds=win(rr)['training_seconds'],R64_val=100*win(rr)['solved_rate'],F4_val=100*win(f)['solved_rate'],
                  delta_pp=100*(win(f)['solved_rate']-win(rr)['solved_rate']),R64_limit_steps=rr[-1]['step']))
    table(OUT/'matched_time_archive.csv',rows)
    return rows
def local():
    print('budget',budget(),flush=True)
    count=0;rows=[]
    for m in (F,M):
        for s in S:
            net,h=load(m,s)
            for size in (8,12,16):
                ds=dataset(size,'validation')
                for params in grid(m,size):
                    if params[1] not in (16,32):continue
                    res=evaluate(m,s,ds,net,h,params);assert res['archive']
                    count+=1
    print('cached',count);export()
if __name__=='__main__':local()
