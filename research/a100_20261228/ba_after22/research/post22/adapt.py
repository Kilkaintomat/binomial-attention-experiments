from interventions import *
from train import schedule
def source(seed):
    return NEW if seed==11 else folder('D_train_'+str(seed))
def eoptions(seed):
    ranked=done('A4_new')['top'] if seed==11 else done('D_train_'+str(seed))['top']
    return [[11,1]]+[v[1:] for v in ranked if v[1:]!=[11,1]][:2]
@torch.no_grad()
def perplexity(model):
    x=np.load('heldout.npy')
    assert x.shape==(200,1024) and digest(x)==read('heldout.json')['sha']
    X.track=False;model.eval();loss=0.
    for i in range(0,len(x),4):
        tokens=torch.tensor(x[i:i+4],device='cuda')
        h=model.model(input_ids=tokens,use_cache=False).last_hidden_state
        for j in range(0,1023,32):
            y=tokens[:,j+1:j+33]
            loss+=F.cross_entropy(model.lm_head(h[:,j:j+y.shape[1]]).flatten(0,1).float(),y.flatten(),reduction='sum').item()
    return math.exp(loss/(200*1023))
def train(dest,c):
    seed=c['seed'];kind=c['kind'];steps=c['steps']
    resumed=kind.startswith('E');checkpoint=source(seed) if resumed else None
    model,data,params=load('base17' if kind=='C' else 'new',seed,checkpoint)
    init=digest(*(p.detach().cpu().numpy() for p in params.values()))
    if kind=='C':
        ref=VT()
        for d in DS:
            v=pack(data,d);u=pack(ref,d)
            for key in ['y','q','chain','ptr']:assert np.array_equal(v[key],u[key])
    if resumed:
        if not (dest/'before.json').exists():put(dest/'before.json',dict(ppl=perplexity(model)))
        before=read(dest/'before.json')['ppl']
    links=eoptions(seed) if resumed else []
    X.heads=heads(links)
    beta=torch.nn.Parameter(torch.full((len(links),),math.log(2.),device='cuda'))
    def pre(i,q,k,n,a):
        if kind in ('E1','E2') and model.training:
            # Auxiliary unmasked QK logits allow an objective for forward v edges.
            # They never enter the causal language model activations.
            for h in X.heads[i]:
                src=q[:,h]
                keys=k[:,h//n]
                for u,v in X.links:
                    fresh=src[torch.arange(len(q),device='cuda')[:,None],u]
                    logits=fresh.float()@keys.float().transpose(1,2)/math.sqrt(src.size(-1))
                    X.ce.append(F.cross_entropy(logits.flatten(0,1),v.flatten()))
        if kind=='E3':
            out=a.clone()
            for h in X.heads[i]:
                b=beta[links.index([i,h])].clamp(-3,3).exp()
                y=a[:,h].float()
                out[:,h]=(y.clamp_min(1e-30).log().mul(b).masked_fill(y==0,-torch.inf)).softmax(-1).to(a.dtype)
            return out
        return a
    def operation(i,out,a,v):
        y=out.clone()
        for h in X.heads[i]:
            z=a[:,h]@v[:,h] if kind=='E3' else out[:,:,h]
            moved=polynomial(a[:,h],v[:,h],X.r,z)
            y[:,:,h]=(z.float()+X.alpha*(moved.float()-z.float())).to(out.dtype)
        return y
    X.pre=pre;X.r=1;X.alpha=c.get('alpha',0.)
    X.custom=operation if kind in ('E1','E2','E3') else None
    groups=[dict(params=list(params.values()))]
    if kind=='E3':groups.append(dict(params=[beta],weight_decay=0.))
    opt=torch.optim.AdamW(groups,lr=.0001,weight_decay=.01)
    trainable=[p for g in groups for p in g['params']]
    ck=dest/'resume.pt';start=0;elapsed=0.;stream='0'*64;trace=[]
    if ck.exists():
        a=torch.load(ck,map_location='cpu',weights_only=False)
        with torch.no_grad():
            for n,p in params.items():p.copy_(a['params'][n])
            beta.copy_(a['beta'])
        opt.load_state_dict(a['opt']);start,stream,trace,elapsed=a['state']
    model.train();tick=time.monotonic()
    micro=2 if os.getenv('TRY','1')=='1' else 1
    for i in range(start,steps):
        cap=8 if resumed else (1,2,4,8)[min(3,i*4//steps)]
        rng=random.Random(3011700000+seed*100000+i)
        rows=[data.row(40000000+seed*100000+int(resumed)*10000000+i*8+k,rng.randint(1,cap),bool(k%2)) for k in range(8)]
        x=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows]);q=rows[0][2]
        stream=digest(bytes.fromhex(stream),x,y)
        for g in opt.param_groups:g['lr']=schedule(i+1,steps)*1.e-4
        opt.zero_grad(set_to_none=True);loss=aux=0.
        X.r=rng.choice([4,8,16]) if kind in ('E2','E3') else 1
        if kind in ('E1','E2'):
            # Variable chain lengths. Use every copy edge, four terminal assignments and one query row.
            left=np.arange(len(data.start),len(data.start)+528,4)
            ptr=np.broadcast_to(np.arange(x.shape[1]),x.shape).copy()
            for b,row in enumerate(x):
                names={row[t]:t for t in left}
                for t in left:ptr[b,t]=names.get(row[t+2],t+2)
                ptr[b,q]=names[row[q]]
            groupsx=[np.full((8,1),q),np.stack([left[row[left+1]==data.copy[0]] for row in x]),np.stack([left[row[left+1]==data.assign[0]] for row in x])]
            edges=[(u,np.take_along_axis(ptr,u,1)) for u in groupsx]
        for b in range(0,8,micro):
            sl=slice(b,b+micro);X.ce=[]
            if kind in ('E1','E2'):X.links=[(torch.tensor(u[sl],device='cuda'),torch.tensor(v[sl],device='cuda')) for u,v in edges]
            z=F.cross_entropy(transfer.scores(model,data,torch.tensor(x[sl],device='cuda')),torch.tensor(y[sl],device='cuda'))
            reg=torch.stack(X.ce).mean() if X.ce else z.new_zeros(())
            ((z+reg*c.get('lam',0))*micro/8).backward()
            loss+=z.item()*micro/8;aux+=reg.item()*micro/8
        torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step()
        j=i+1;spent=elapsed+time.monotonic()-tick
        if j%10==0 or j in (1,steps):
            row=dict(step=j,loss=loss,supervision=aux,r=X.r,lr=opt.param_groups[0]['lr'],seconds=spent,beta=beta.detach().exp().tolist() if kind=='E3' else None)
            trace.append(row);put(dest/'progress.json',row);table(dest/'trace.csv',trace);print(row,flush=True)
        if j%500==0 or j==steps:save(ck,dict(state=(j,stream,trace,spent),params={k:v.detach().cpu() for k,v in params.items()},opt=opt.state_dict(),beta=beta.detach().cpu()))
    save(dest/'adapter.pt',{k:v.detach().cpu() for k,v in params.items()})
    train_sec=trace[-1]['seconds']
    if resumed:save(dest/'beta.pt',beta.detach().cpu())
    summary=dict(stream=stream,init=init,steps=steps,train_seconds=train_sec)
    if not resumed:
        if kind=='C':
            ref=VT()
            # Aligned graphs and schedule, tokenizer ids differ.
            assert len(model.model.layers)==28
        rows,stats=evaluate(model,data,dest,track=True,probes=kind=='D',bs=8)
        top=rank(stats)
        finish(dest,direct=average(rows),shuffle=average(rows,order='shuffle'),top=top[:3],selected=[z[1:] for z in top if z[0]>=.3],**summary)
        return
    if steps==150:
        X.r=1
        rows,_=evaluate(model,data,dest,depths=DS[:8])
        finish(dest,direct=average(rows),shuffle=average(rows,order='shuffle'),**summary);return
    allrows=[];pplrows=[]
    for r in ([1] if kind=='E0' else [1,8,16,32,64]):
        X.r=r
        rows,_=evaluate(model,data,dest/f'r{r}',depths=range(1,33),track=True,bs=8)
        allrows.extend(dict(r=r,**row) for row in rows)
        ppl=perplexity(model)
        pplrows.append(dict(r=r,before=before,after=ppl,change=100*(ppl/before-1)))
        table(dest/'ppl.csv',pplrows);table(dest/'metrics.csv',allrows)
    finish(dest,**summary)
if __name__=='__main__':train(*args())
