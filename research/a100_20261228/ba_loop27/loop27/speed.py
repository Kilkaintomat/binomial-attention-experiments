"""Paired FP32 timings. Compile a single block to avoid unrolling 128 copies."""
from .base import *
import gc,subprocess
from torch.nn import functional as fn
from torch.utils.checkpoint import checkpoint as recompute
from transport_reasoning.data import tree_maze,path_label
from transport_reasoning.filters import action
from .evalmaze import dataset
def batch_for(size,b):
    if size<32:return dataset(size,'validation').batch(np.arange(b),DEV)
    rng=np.random.default_rng(20261227)
    n=size*size;x=np.zeros((b,n,8),np.float32);mask=[];ys=[]
    for i in range(b):
        a=tree_maze(size,rng,'dfs');s,t=rng.choice(n,2,replace=False)
        y=path_label(a,s,t);ys.append(y);mask.append(a)
        idx=np.arange(n)
        for j,d in enumerate((-size,size,-1,1)):
            valid=(idx+d>=0)&(idx+d<n);x[i,valid,j]=a[idx[valid],idx[valid]+d]
        x[i,:,4]=idx//size;x[i,:,5]=idx%size;x[i,s,6]=1;x[i,t,7]=1
    return {k:torch.as_tensor(np.asarray(val),device=DEV) for k,val in dict(x=x,mask=mask,y=ys).items()}
def neighbors(mask):
    b,n,_=mask.shape;s=math.isqrt(n)
    pos=torch.arange(n,device=mask.device)
    idx=pos[:,None]+torch.tensor([0,-s,s,-1,1],device=mask.device)
    inside=(idx>=0)&(idx<n);safe=idx.clamp(0,n-1)
    valid=mask[:,pos[:,None],safe]&inside
    return (safe+torch.arange(b,device=mask.device)[:,None,None]*n).flatten(),valid
def gather(z,indices):
    b,h,n,d=z.shape
    return z.transpose(1,2).reshape(-1,h,d).index_select(0,indices).view(b,n,5,h,d).permute(0,3,1,2,4)
def block(layer,x,support,backend,trace=None):
    if trace is not None:trace.start()
    b,n,d=x.shape;h=layer.c.heads;hd=d//h
    q,k,v=layer.qkv(layer.ln1(x)).reshape(b,n,3,h,hd).permute(2,0,3,1,4).unbind(0)
    if backend=='sdpa':
        y=fn.scaled_dot_product_attention(q,k,v,attn_mask=support[:,None])
    elif backend=='sparse':
        idx,valid=support
        scores=(q.unsqueeze(-2)*gather(k,idx)).sum(-1)/math.sqrt(hd)
        a=scores.masked_fill(~valid[:,None],-torch.inf).softmax(-1)
        z=v;y=torch.zeros_like(z)
        for w in layer.fixed_coeff.unbind():
            z=(a.unsqueeze(-1)*gather(z,idx)).sum(-2)
            y=y+w*z
    else:
        logits=(q@k.transpose(-1,-2))/math.sqrt(hd)
        a=logits.masked_fill(~support[:,None],-torch.inf).softmax(-1)
        if trace is not None:trace.event('attention')
        y=action(a,v,layer.fixed_coeff)
        if trace is not None:trace.event('transport')
    x=x+layer.out(y.transpose(1,2).reshape(b,n,d))
    if trace is not None:trace.event('output')
    x=x+layer.ff(layer.ln2(x))
    if trace is not None:trace.event('ffn')
    return x
class Trace:
    def __init__(self):self.spans=[]
    def start(self):
        self.last=torch.cuda.Event(enable_timing=True);self.last.record()
    def event(self,key):
        prev=self.last;self.start();self.spans.append((key,prev,self.last))
    def sum(self):
        sync();return {k:sum(a.elapsed_time(b) for name,a,b in self.spans if name==k) for k in ('attention','transport','output','ffn')}
@functools.lru_cache(None)
def kernel(backend):
    def call(layer,x,support):return block(layer,x,support,backend)
    return torch.compile(call,fullgraph=True,dynamic=False)
def runner(net,batch,mode,checkpoint=False,trace=None):
    if mode=='raw' and not checkpoint and trace is None:return lambda:net(batch)
    backend='sparse' if 'sparse' in mode else 'sdpa' if 'sdpa' in mode else 'dense'
    op=kernel(backend) if 'compile' in mode else lambda l,x,s:block(l,x,s,backend,trace)
    c=net.c
    def run():
        x=net.embedding(batch['x'])
        freq=torch.exp(-math.log(10000)*torch.arange(c.width//4,device=x.device)/(c.width//4))
        a=batch['x'][:,:,4:6,None]*freq
        x=x+torch.cat([a.sin(),a.cos()],-1).reshape_as(x)
        support=neighbors(batch['mask']) if backend=='sparse' else batch['mask']
        layers=[net.blocks[0]]*c.recurrent_steps if c.method=='recurrent' else net.blocks
        for layer in layers:
            if checkpoint:x=recompute(op,layer,x,support,use_reentrant=False,preserve_rng_state=False)
            else:x=op(layer,x,support)
        return net.readout(net.norm(x))
    return run
def model_for(m,reach):
    if m in (X,Y):
        net=fresh(m,config(m,11)).to(DEV)
        template,h=load(R,11)
        net.load_state_dict({k:v for k,v in template.state_dict().items() if not k.endswith('fixed_coeff')},strict=False)
    else:net,h=load(m,11)
    t,r=(reach,1) if m==R else (NATIVE[m][0],reach//NATIVE[m][0])
    return adjust(net,m,t,r).eval(),h,t,r
def alone():
    r=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    # Some runtimes expose host PIDs. Compare with the set present immediately after our own CUDA init.
    return frozenset(r.split())
def ops(b,n,t,r,backend):
    d=128;k=5 if 'sparse' in backend else n
    return dict(attention_matmuls=t,transport_matmuls=t*r,linear_matmuls=4*t+2,
        forward_gemm_multiplications=b*n*(9*d+t*(12*d*d+(1+r)*k*d)),neighbor_slots=k)
def measure(size,b,reach,m,mode,task):
    path=OUT/'time'/f'{size}_{b}_{reach}_{m}_{mode}_{task}.json'
    if path.exists():return read(path)
    train=task=='train'
    # At 1024 positions one dense attention matrix occupies 1 GiB per layer (B64).
    # Common rematerialization for this whole cell, including sparse and SDPA.
    ckpt=train and size==32 and b==64
    net,h,t,r=model_for(m,reach)
    batch=batch_for(size,b)
    net.train(train)
    opt=torch.optim.AdamW(net.parameters(),lr=0.,weight_decay=.01) if train else None
    run=runner(net,batch,mode,ckpt)
    info=dict(size=size,batch=b,reach=reach,model=m,mode=mode,task=task,T=t,r=r,weight_sha=h,
              source=R if m in (X,Y) else m,checkpointing=ckpt,**ops(b,size*size,t,r,mode))
    # No weight changes in the timing loop. lr=0 still runs the AdamW kernels.
    def iteration():
        if train:
            opt.zero_grad(set_to_none=True)
            loss=loss_for(run(),batch,net.c,POS)
            if not torch.isfinite(loss):raise FloatingPointError(m)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        else:run()
    with torch.no_grad():
        ref=net(batch)
        candidate=runner(net,batch,mode)()
        if not torch.isfinite(ref).all() or not torch.isfinite(candidate).all():raise FloatingPointError(mode)
        info['max_abs_logit_diff']=float((ref-candidate).abs().max())
        info['mask_agreement']=float(((ref>=0)==(candidate>=0)).float().mean())
        del ref,candidate
    with torch.set_grad_enabled(train):
        for i in range(20):iteration()
        sync()
        baseline=alone()
        if len(baseline)>1:raise InterruptedError('foreign GPU process')
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for i in range(100):
            sync();start=time.perf_counter_ns();iteration();sync()
            times.append((time.perf_counter_ns()-start)/1e6)
        peak=torch.cuda.max_memory_allocated()
        if alone()!=baseline:raise InterruptedError('changed GPU occupancy')
        q1,med,q3=map(float,np.percentile(times,[25,50,75]))
        info.update(q1_ms=q1,median_ms=med,q3_ms=q3,peak_bytes=peak,samples_ms=times,warmups=20)
        if mode=='raw' and not train and m in (F,R) and reach in (64,128):
            traces=[]
            for j in range(100):
                tr=Trace();runner(net,batch,mode,trace=tr)();traces.append(tr.sum())
            for key in traces[0]:
                info[key+'_ms']=float(np.median([z[key] for z in traces]))
    put(path,info)
    return info
def export_time():
    rows=[read(p) for p in (OUT/'time').glob('*.json')]
    for row in rows:row.pop('samples_ms',None)
    rows.sort(key=lambda z:(z['size'],z['batch'],z['reach'],z['model'],z['task'],z['mode']))
    table(OUT/'timing.csv',rows)
    return rows
def C():
    assert DEV=='cuda'
    if hasattr(torch,'_dynamo'):
        torch._dynamo.config.cache_size_limit=512
        torch._dynamo.config.accumulated_cache_size_limit=2048
    for size in (8,12,16,32):
        for b in (1,64):
            for reach in (64,128,32,256):
                if reach in (32,256) and size==32:continue
                for m in ((R,F) if reach in (32,256) else (R,F,X,Y)):
                    extra='sdpa' if m==R else 'sparse'
                    for mode in (('raw',) if reach in (32,256) else ('raw','compile',extra,'compile_'+extra)):
                        for task in (('forward',) if reach in (32,256) else ('forward','train')):
                            err=OUT/'time_errors'/f'{size}_{b}_{reach}_{m}_{mode}_{task}.json'
                            if err.exists():continue
                            while True:
                                try:
                                    measure(size,b,reach,m,mode,task);break
                                except InterruptedError:
                                    time.sleep(120)
                                except Exception as e:
                                    print('timing exception',size,b,reach,m,mode,task,str(e)[:240])
                                    put(err,dict(size=size,batch=b,reach=reach,model=m,mode=mode,task=task,error=type(e).__name__,reason=str(e)[:300]))
                                    break
                            gc.collect();torch.cuda.empty_cache()
                print('timed',size,b,reach,flush=True)
                export_time()
