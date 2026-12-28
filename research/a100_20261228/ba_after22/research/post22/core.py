from base import *
import torch,numpy as np
import big22 as prev
from model import hf,original,polynomial
from matrix22 import dataset,DS,SELECT
from vt22 import VT
from torch.nn import functional as F
import transfer
from types import SimpleNamespace
from functools import lru_cache
NEW=Path('follow/results/20261218_2/2b_base_11')
PILOT=Path('pilot/runs/transfer/D-vanilla-11')
X=SimpleNamespace(track=False,custom=None,heads={},op=None,probe=None)
def patch(native):
    def forward(module,query,key,value,attention_mask,*args,**kw):
        out,a=native(module,query,key,value,attention_mask,*args,**kw)
        i=module.layer_idx
        if X.custom and i in X.heads and getattr(X,'pre',None):
            a=X.pre(i,query,key,module.num_key_value_groups,a)
        if X.track:
            b=torch.arange(len(a),device=a.device)[:,None]
            for k,(u,v) in enumerate(X.links):
                z=a.transpose(1,2)[b,u].float()
                targ=v[...,None,None].expand(-1,-1,z.size(2),1)
                mass=z.gather(-1,targ).squeeze(-1)
                hit=z.argmax(-1)==v[...,None]
                ent=-(z*z.clamp_min(1e-30).log()).sum(-1)
                s=torch.stack([mass,hit.float(),ent,z[:,:,:,0]],-1).mean(1).sum(0)
                X.stats[i,k]=X.stats.get((i,k),0)+s.detach()
        if X.custom and i in X.heads:
            return X.custom(i,out,a,value.repeat_interleave(module.num_key_value_groups,dim=1)),a
        return out,a
    return forward
def load(tag,seed=11,checkpoint=None):
    size='17b' if tag=='base17' else '2b'
    path=Path('weights/17b' if size=='17b' else 'pretrained')
    if size=='17b':
        assert read(path/'ready.json')['name']=='Qwen/Qwen3-1.7B-Base'
        from transformers.models.qwen3 import modeling_qwen3 as q3
        if not hasattr(q3,'native_post22'):q3.native_post22=q3.eager_attention_forward
        q3.eager_attention_forward=patch(q3.native_post22)
        model,info=q3.Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
        for k in ('missing_keys','mismatched_keys','error_msgs'):assert not info.get(k)
        model=model.requires_grad_(False).eval().cuda()
    else:
        hf.eager_attention_forward=patch(original);model=transfer.load()
    data=VT(path)
    torch.manual_seed(seed);random.seed(seed)
    params={}
    if tag=='pilot':
        params,_=transfer.attach(model,SELECT,'vanilla')
        prev.restore(params,PILOT/'adapter.pt')
    elif tag!='frozen':
        params=prev.adapters(model,size)
        if checkpoint:prev.restore(params,Path(checkpoint)/'adapter.pt')
    model.eval()
    return model,data,params
def maps(data,x,q,d):
    idx=np.arange(len(x))
    left=np.arange(len(data.start),len(data.start)+528,4)
    ids=x[:,left];lookup=np.full((len(x),int(max(data.name))+1),-1,np.int32)
    lookup[idx[:,None],ids]=left
    ptr=np.broadcast_to(np.arange(x.shape[1]),x.shape).copy()
    r,c=np.nonzero(x[:,left+1]==data.copy[0])
    ptr[r,left[c]]=lookup[r,x[r,left[c]+2]]
    r,c=np.nonzero(x[:,left+1]==data.assign[0]);ptr[r,left[c]]=left[c]+2
    u=np.full(len(x),q);ptr[idx,u]=lookup[idx,x[idx,q]]
    path=[u]
    for k in range(d+2):path.append(ptr[idx,path[-1]])
    z=np.stack(path,1)
    assert (z>=0).all() and np.isin(x[idx,z[:,-1]],data.options).all()
    return ptr,z
@lru_cache(48)
def pack(data,d,start=500000):
    row=dataset(data,d,base=start)
    x=row['x'];p,z=maps(data,x,row['q'],d)
    assert np.array_equal(x[np.arange(512),z[:,-1]],np.asarray(data.options)[row['y']])
    if start==500000 and data.options[0]==2438 and d in DS:
        assert digest(x,row['y'],row['p'])==read('follow/results/20261218_0/oracle/done.json')['splits'][str(d)]
    return dict(**row,ptr=p,chain=z)
def prep(row,sl):
    x,p,z,old=[torch.as_tensor(row[k][sl],device='cuda',dtype=torch.long) for k in ('x','ptr','chain','p')]
    X.ptr=p;X.old=old;X.z=z;X.q=row['q']
    X.links=[(z[:,:1],z[:,1:2]),(z[:,1:-2],z[:,2:-1]),(z[:,-2:-1],z[:,-1:])]
    return x
def metrics(logits,gold,order,d,**kw):
    correct=logits.argmax(-1)==gold
    return dict(depth=d,order=order,n=len(gold),acc=float(correct.mean()),all4=float(correct.reshape(4,-1).all(0).mean()),**kw)
def summarize_heads(d,order,n):
    rows=[]
    for (layer,k),values in sorted(X.stats.items()):
        for h,(s,hit,ent,sink) in enumerate((values/n).tolist()):
            rows.append(dict(depth=d,order=order,layer=layer,head=h,kind='qcv'[k],s=s,argmax=hit,entropy=ent,sink=sink))
    return rows
@torch.no_grad()
def evaluate(model,data,dest,depths=DS,orders=('direct','shuffle'),track=False,bs=16,probes=False,reference=False):
    model.eval();dest.mkdir(parents=True,exist_ok=True)
    rows=[];stats=[];X.track=track
    hooks=[];hidden={}
    if probes:
        def capture(i):
            def hook(m,inp,out):
                t=out[0] if isinstance(out,tuple) else out
                hidden[i]=t[:,X.q].detach().clone()
            return hook
        hooks=[m.register_forward_hook(capture(i)) for i,m in enumerate(model.model.layers)]
    for depth in depths:
        row=pack(data,depth)
        for order in orders:
            target=dest/f'{depth}_{order}.json'
            if not target.exists():
                part=0 if order=='direct' else 1
                ind=np.arange(part,512,2);X.stats={};out=[];feats=[]
                for j in range(0,len(ind),bs):
                    sl=ind[j:j+bs];x=prep(row,sl)
                    logits=transfer.scores(model,data,x)
                    out.append(logits.cpu().numpy())
                    if probes:feats.append(torch.stack([hidden[i] for i in range(24)],dim=1).cpu())
                pred=np.concatenate(out);assert np.isfinite(pred).all()
                if reference:
                    ref=np.load(NEW/'after'/f'd{depth}.npz')['logits'][ind]
                    assert np.array_equal(pred.argmax(-1),ref.argmax(-1)),(depth,order,float(abs(pred-ref).max()))
                gold=row['y'][ind]
                if probes:save(dest/f'probe{depth}_{order}.pt',torch.cat(feats))
                met=metrics(pred,gold,order,depth,hash=digest(row['x'][ind],gold))
                np.savez(dest/f'{depth}_{order}.npz',pred=pred,gold=gold)
                put(target,dict(metric=met,stats=summarize_heads(depth,order,len(ind)) if track else []))
                print(dest.name,met,flush=True)
            info=read(target);rows.append(info['metric']);stats+=info['stats']
            put(dest/'progress.json',info['metric']);table(dest/'metrics.csv',rows)
    if stats:table(dest/'heads.csv',stats)
    for h in hooks:h.remove()
    X.track=False
    return rows,stats
def rank(stats):
    scores={}
    for h in stats:
        if h['depth']<=8 and h['kind']=='q' and h['order']=='direct':scores.setdefault((h['layer'],h['head']),[]).append(h['s'])
    return sorted([(statistics.mean(v),i,h) for (i,h),v in scores.items()],reverse=True)
def average(rows,ds=range(1,9),order='direct'):
    return statistics.mean(r['acc'] for r in rows if r['order']==order and r['depth'] in ds)
if __name__=='__main__':
    dest,cfg=args();tag=cfg['tag']
    m,data,_=load(tag,checkpoint=NEW if tag=='new' else None)
    rows,stats=evaluate(m,data,dest,track=True,bs=16 if os.getenv('TRY')=='1' else 8,probes=tag=='new',reference=tag=='new')
    top=rank(stats);assert len(top)==48
    finish(dest,direct=average(rows),shuffle=average(rows,order='shuffle'),top=top[:3],selected=[z[1:] for z in top if z[0]>=.3])
