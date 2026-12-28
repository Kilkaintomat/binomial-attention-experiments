"""Direct and counterfactual evaluation of tied attention blocks on fixed validation batches."""
from modelsS import *
from collections import defaultdict
from torch.nn.functional import cosine_similarity as cosine
from soft22 import merge
from model import polynomial

def weights(q,k,mask):
    return (q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])).masked_fill(~mask,-torch.inf).softmax(-1)
def attention(b,t,mask):
    q=b.project(b.q,t,8)
    k=b.project(b.k,t,4)
    return weights(q,k.repeat_interleave(2,dim=1),mask),q,k
def unroll(b,x,mask,stored=None,power=None):
    t=b.ln(x)
    if stored is None:a,q,k=attention(b,t,mask)
    else:a,q,k=stored,None,None
    v=b.values(t)
    msg=b.o(merge(a@v if power is None else polynomial(a,v,power)))
    y=x+msg
    if power is None:y=y+b.ff(b.ln2(y))
    return y,(x,t,a,msg,y),q,k
def recover(data,step,slot,device):
    if data['format']=='indexed':
        p=data['idx'].to(device).long()
        val=data['a'][step,slot].to(device)
        N=p.size(2)
        return val.new_zeros((*val.shape[:3],N)).scatter_add_(-1,p.expand_as(val),val)
    q,k=data['q'][step,slot].to(device),data['k'][step,slot].to(device)
    return weights(q,k.repeat_interleave(2,dim=1),data['mask'].to(device))
def store_maps(f,kind,trace,factors,mask):
    # Store every entry exactly for the sparse models. Store softmax factors for dense text.
    if kind=='text':
        q,k=zip(*factors)
        record=dict(format='masked_qk',mask=mask.cpu(),q=torch.stack(q).view(len(trace),2,*q[0].shape),k=torch.stack(k).view(len(trace),2,*k[0].shape))
    else:
        degree=int(mask.sum(-1).max())
        idx=mask.byte().topk(degree,dim=-1).indices
        vals=torch.stack([torch.stack([row[2].gather(-1,idx.expand(-1,8,-1,-1))for row in pair])for pair in trace])
        record=dict(format='indexed',idx=idx.short().cpu(),a=vals.cpu())
    for slot in (0,1):
        for step in (0,len(trace)-1):
            torch.testing.assert_close(recover(record,step,slot,mask.device),trace[step][slot][2],atol=0,rtol=0)
    save(f,record)
def masks_for(b):
    path=b['path'];first=torch.zeros_like(path);first[:,0]=True
    return dict(all=torch.ones_like(path),path=path,other=~path,first=first)
def pairgrid(T):
    return sorted(set([(i,i+1)for i in range(T-1)]+[(i,T-1)for i in range(T-1)]+[(0,i)for i in range(1,T)]))
def cuts(T):
    return sorted({v for v in [1,2,3,4,T//2,T]if 1<=v<=T})
def add_pair(acc,key,a,b,masks):
    x,t,w,_,_=a;x1,t1,w1,_,_=b
    diff=w-w1
    dist=.5*diff.abs().sum(-1)
    agree=(w.argmax(-1)==w1.argmax(-1)).float()
    num=diff.square().sum(-1);den=w.square().sum(-1)
    v=torch.stack((cosine(x,x1,dim=-1),cosine(t,t1,dim=-1),x.norm(dim=-1),x1.norm(dim=-1)),-1)
    for name,p in masks.items():
        wt=p[:,None].float()
        ok=p.any(1)
        n=p.sum().float()
        rel=(((num*wt).sum(-1)/(den*wt).sum(-1).clamp_min(1.e-24)).sqrt()*ok[:,None]).sum(0)
        h=torch.stack(((dist*wt).sum((0,2)),(agree*wt).sum((0,2)),rel),-1)
        state=(v*p[:,:,None]).sum((0,1))
        z=torch.cat((n.view(1),ok.sum().float().view(1),state,h.flatten()))
        acc[key+(name,)]+=z
def add_step(acc,key,x,y,L,masks):
    delta=y-x
    v=torch.stack((delta.square().sum(-1),L.square().sum(-1),(delta-L).square().sum(-1),
        (delta*L).sum(-1),x.norm(dim=-1),y.norm(dim=-1),cosine(x,y,dim=-1)),-1)
    for name,p in masks.items():
        vals=(v*p[:,:,None]).sum(1)
        n,l,err,dot,n0,n1,sim=vals.unbind(1)
        good=n>1.e-20
        ratio=(err/n.clamp_min(1.e-20)).sqrt()
        cs=dot/(n*l).clamp_min(1.e-20).sqrt()
        acc[key+(name,)]+=torch.stack((p.sum().float(),good.sum().float(),
            n0.sum(),n1.sum(),sim.sum(),(ratio*good).sum(),(cs*good).sum(),(l/n.clamp_min(1.e-20)).sqrt().mul(good).sum()))
def dist_rows(a,b):
    att=[];states=[];lin=[]
    for (T,slot,i,j,g),z in sorted(a.items()):
        n,k,x,ln,x0,x1,*hs=z.cpu().tolist()
        if not n:continue
        row=dict(T=T,slot=slot,t=i+1,u=j+1,adjacent=int(j==i+1),to_last=int(j+1==T),from_first=int(i==0),group=g,rows=int(n))
        states.append(dict(**row,cos_x=x/n,cos_ln=ln/n,norm_x=x0/n,norm_next=x1/n,growth=x1/max(x0,1.e-24)))
        for h in range(8):
            tv,hit,fro=hs[3*h:3*h+3]
            att.append(dict(**row,head=h,tv=tv/n,argmax=hit/n,fro=fro/k))
    for (slot,i,g),z in sorted(b.items()):
        n,k,x,y,sim,ratio,cs,size=z.cpu().tolist()
        if n and k:lin.append(dict(slot=slot,t=i+1,group=g,rows=int(n),norm_x=x/n,norm_after=y/n,
            cosine=sim/n,unexplained=ratio/k,cos_linear=cs/k,linear_ratio=size/k))
    return att,states,lin
def run_batch(m,b,c,cache=None,native=True):
    kind=c['family'];T=c['T'];z,mask,ids=prepare_loop(m,b,kind)
    trace=[];ends=[];factors=[];ref=defaultdict(int);step=defaultdict(int)
    groups=masks_for(b)
    for i in range(2*T):
        in0=z;pair=[]
        for slot,j in enumerate(ids):
            z,rec,q,k=unroll(m.blocks[j],z,mask)
            if native and i==0:
                baseline=block(m.blocks[j],rec[0],mask)
                torch.testing.assert_close(z,baseline,atol=1.5e-4,rtol=1.e-4)
            if kind=='text' and cache is not None:factors.append((q.cpu(),k.cpu()))
            pair.append(rec)
            add_step(step,(slot,i),rec[0],z,rec[3],groups)
        add_step(step,(2,i),in0,z,pair[0][3]+pair[1][3],groups)
        trace.append(pair);ends.append(z)
    if cache is not None:store_maps(cache,kind,trace,factors,mask)
    pred={}
    for H in (T,2*T):
        for i,j in pairgrid(H):
            for slot in (0,1):add_pair(ref,(H,slot,i,j),trace[i][slot],trace[j][slot],groups)
        def output(y):return decode(m,b,kind,y).argmax(-1)
        baseline=output(ends[H-1]);pred[H,'baseline',H]=baseline
        for cut in cuts(H):
            saved=trace[cut-1];start=ends[cut-1]
            for op in ('freeze','transport'):
                y=start
                if cut<H:
                    count=H-cut if op=='freeze' else 1
                    power=None if op=='freeze' else 2*(H-cut)
                    for _ in range(count):
                        for slot,j in enumerate(ids):
                            y=unroll(m.blocks[j],y,mask,stored=saved[slot][2],power=power)[0]
                pred[H,op,cut]=output(y)
                if cut==H:assert torch.equal(pred[H,op,cut],baseline)
    return ref,step,pred
def accuracy(d,c,allpred,b):
    truth=b['y'].cpu().numpy()
    if truth.ndim==2:
        lengths=truth.sum(1)-1
        groups=dict(all=lengths>=0,short=lengths<=8,long=lengths>8)
    else:
        groups=dict(all=np.ones(len(truth),bool),direct=np.arange(len(truth))<len(truth)//2,shuffle=np.arange(len(truth))>=len(truth)//2)
    rows=[];bundle=dict(gold=truth)
    for (H,op,m),v in allpred.items():
        p=np.concatenate(v);base=np.concatenate(allpred[H,'baseline',H])
        bundle[f't{H}_{op}_{m}']=p.astype(np.uint8)
        valid=(p==truth).reshape(len(p),-1).all(1);orig=(base==truth).reshape(len(p),-1).all(1)
        for group,mask in groups.items():
            n=int(mask.sum())
            if not n:continue
            correct=int(valid[mask].sum());ref=int(orig[mask].sum())
            rows.append(dict(T=H,op=op,m=m,remaining=H-m,r=2*(H-m) if op=='transport' else 0,
                        group=group,n=n,correct=correct,acc=correct/n,baseline=ref/n,loss_pp=100*(ref-correct)/n,
                        lost=int((orig&~valid&mask).sum()),gained=int((~orig&valid&mask).sum())))
    np.savez_compressed(d/'predictions.npz',**bundle)
    table(d/'accuracy.csv',rows)
    return rows

@torch.inference_mode()
def measure(d,c,device='cuda',n=256,model=None):
    m=restore(c,device) if model is None else model.eval()
    b=inputs(c,device,n)
    sign=digest(b['x'].cpu().numpy(),b['y'].cpu().numpy())
    sigfile=OUT/('input_'+c['family']+'_'+c['task']+'.json')
    if sigfile.exists():assert read(sigfile)==sign
    else:put(sigfile,sign)
    arch=d/'attention';arch.mkdir(exist_ok=True)
    bs={'graph':32,'vt':4,'text':2 if c['task']=='maze12' else 8}[c['family']]
    if os.getenv('TRY')=='2':bs=max(1,bs//2)
    ref=defaultdict(int);step=defaultdict(int);allpred=defaultdict(list)
    for j in range(0,n,bs):
        chunk={k:v[j:j+bs]for k,v in b.items()}
        cache=arch/f'{j:03}_{min(j+bs,n):03}.pt'
        a,t,p=run_batch(m,chunk,c,cache if not cache.is_file()else None,j==0)
        for k,v in a.items():ref[k]+=v
        for k,v in t.items():step[k]+=v
        for k,v in p.items():allpred[k].append(v.cpu().numpy())
        progress(d,n=min(j+bs,n),T=c['T'])
    ar,sr,li=dist_rows(ref,step)
    table(d/'attention.csv',ar);table(d/'states.csv',sr);table(d/'linear.csv',li)
    scores=accuracy(d,c,allpred,b)
    done(d,examples=n,n_pairs=len(ar),hash=sign,base=[r['acc']for r in scores if r['group']=='all'and r['op']=='baseline'])

@torch.inference_mode()
def qwen(d,c):
    from core import load,transfer
    from vt26 import src26
    small=c['family']=='qwen17'
    model,data,_=load('base17' if small else 'new',11,Path('results/20261222_C_train')if small else src26(11))
    model.eval()
    report=[];records=[]
    for depth in (4,8):
        x,y,p,pm=vt_examples(depth)
        sign=digest(x,y)
        signature=OUT/f'input_vt_d{depth}.json'
        if signature.exists():assert read(signature)==sign
        else:put(signature,sign)
        tokens,pos=vt_qwen(data,x)
        assert data.enc(data.decode(tokens[0].tolist()))==tokens[0].tolist()
        def hook(i):
            def capture(layer,args,kwargs,out):
                v=args[0] if args else kwargs['hidden_states']
                w=out[0] if isinstance(out,tuple)else out
                val=cosine(v.float(),w.float(),dim=-1)
                for group,col in [('question',val[:,pos]),('all',val.mean(1))]:
                    stats[i,group]+=col.sum()
            return capture
        stats=defaultdict(int)
        handles=[layer.register_forward_hook(hook(i),with_kwargs=True)for i,layer in enumerate(model.model.layers)]
        try:
            bs=16 if os.getenv('TRY')!='2'else 8
            pred=torch.cat([transfer.scores(model,data,torch.as_tensor(tokens[j:j+bs],device='cuda'))for j in range(0,len(tokens),bs)]).argmax(-1).cpu().numpy()
        finally:
            for h in handles:h.remove()
        np.savez_compressed(d/f'd{depth}.npz',pred=pred,gold=y)
        for (i,g),v in stats.items():
            t='full' if small or model.config.layer_types[i]=='full_attention' else 'Gated DeltaNet'
            report.append(dict(depth=depth,layer=i,type=t,group=g,cosine=float(v)/len(x),influence=1.-float(v)/len(x),n=len(x)))
        records.append(dict(depth=depth,accuracy=float((pred==y).mean()),hash=sign))
        progress(d,**records[-1])
    if not small:assert len({r['layer']for r in report if r['type']=='full'})==6
    table(d/'layers.csv',report);table(d/'prompts.csv',records);done(d,depths=[4,8],seed=11)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    d=Path(sys.argv[1]);c=read(d/'spec.json')
    {'train':train_graph,'loop':measure,'qwen':qwen}[c['kind']](d,c)
