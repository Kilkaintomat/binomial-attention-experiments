"""C/D. Frozen Qwen3.5-2B head discovery, then zero-initialized Q/K/V/O LoRA."""
from pathlib import Path
import math, json, statistics, random, hashlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import hf,bind
from train import atomic,schedule
from probe_data import VT

ROOT=Path('runs/transfer')
LAYERS=[3,7,11,15,19,23]
ALPHAS=(.25,)
DEVICE='cuda'

def load():
    m,info=hf.Qwen3_5ForCausalLM.from_pretrained('pretrained',local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):assert not info.get(k),k
    assert [i for i,t in enumerate(m.config.layer_types) if t=='full_attention']==LAYERS
    m.requires_grad_(False)
    return m.to(DEVICE).eval()

def scores(m,data,x):
    states=m.model(input_ids=x,use_cache=False).last_hidden_state[:,-1]
    return F.linear(states,m.lm_head.weight[data.options]).float()

@torch.no_grad()
def discover(m,data,base):
    # select on one dev sample, independently confirm against same-role distractors
    logs={i:[] for i in LAYERS}
    def observe(layer,a):
        aa=a[:,:,q,:].gather(-1,idx[:,None].expand(-1,a.size(1),-1)).float()
        logs[layer].append((aa[:,:,0]-aa[:,:,1:].mean(-1)).cpu())
    bind(m.model,observe=observe)
    for i in range(0,128,4):
        x,y,q,idx=data.make(base+i,[1+((i+k)//2)%8 for k in range(4)],DEVICE)
        scores(m,data,x)
    result=[]
    for i in LAYERS:
        values=torch.cat(logs[i],dim=0)
        for h in range(values.size(1)):
            a=values[:,h]
            result.append(dict(layer=i,head=h,lift=a.mean().item(),se=a.std().item()/math.sqrt(len(a)),
                               direct=a[::2].mean().item(),shuffle=a[1::2].mean().item()))
    bind(m.model)
    return sorted(result,key=lambda r:-r['lift'])

def choose(select,confirm):
    heads={}
    for s in select:
        i,h=s['layer'],s['head']
        if i not in heads:heads[i]=h
        if len(heads)==2:break
    for i,h in heads.items():
        v=next(r for r in confirm if r['layer']==i and r['head']==h)
        if v['lift']<=1.96*v['se'] or min(v['direct'],v['shuffle'])<=0:return None
    return heads

@torch.no_grad()
def validate(m,data,path,base):
    m.eval();records=[]
    for d in (1,2,3,4,8,16,32):
        for j in range(0,64,4):
            x,y,_,_=data.make(base+d*1000+j,[d]*4,DEVICE)
            logits=scores(m,data,x)
            assert torch.isfinite(logits).all()
            records.extend([[d,k%2,int(y[k]),*l] for k,l in enumerate(logits.tolist())])
    arr=np.asarray(records)
    np.save(path,arr)
    return {f'd{d}_{o}':float((sub[:,2]==sub[:,3:].argmax(1)).mean())
        for d in (1,2,3,4,8,16,32) for i,o in enumerate(('direct','shuffle'))
        for sub in [arr[(arr[:,0]==d)&(arr[:,1]==i)]]}

def frozen(data):
    m=load()
    first=discover(m,data,100000)
    verify=discover(m,data,200000)
    heads=choose(first,verify)
    atomic(ROOT/'heads.json',dict(selection=first,confirmation=verify,heads=heads))
    print('C confirmed heads',heads,flush=True)
    results={'vanilla':validate(m,data,ROOT/'C-base.npy',300000)}
    if heads:
        rng=random.Random(9217)
        control={i:rng.choice([z for z in range(m.config.num_attention_heads) if z!=h]) for i,h in heads.items()}
        for name,which in [('selected',heads),('random',control)]:
            bind(m.model,4,which,torch.tensor(.25,device=DEVICE))
            results[name]=dict(heads=which,accuracy=validate(m,data,ROOT/('C-'+name+'.npy'),300000))
    atomic(ROOT/'C.json',results)
    return heads

class Adapter(nn.Module):
    def __init__(self,layer,hd=None):
        super().__init__()
        self.base=layer
        self.hd=hd
        n=layer.out_features//(2 if hd else 1)
        self.down=nn.Linear(layer.in_features,16,bias=False,device=layer.weight.device,dtype=torch.float32)
        self.up=nn.Linear(16,n,bias=False,device=layer.weight.device,dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        y=self.base(x)
        delta=(self.up(self.down(x.float()))*2.).to(y.dtype)
        if self.hd:
            q=delta.view(*x.shape[:-1],-1,self.hd)
            delta=torch.cat((q,torch.zeros_like(q)),dim=-1).reshape_as(y)
        return y+delta

def attach(m,heads,mode):
    for i in heads:
        attn=m.model.layers[i].self_attn
        for p in ('q','k','v','o'):
            name=p+'_proj'
            a=Adapter(getattr(attn,name),attn.head_dim if p=='q' else None)
            setattr(attn,name,a)
    alpha=nn.Parameter(torch.zeros((),device=next(m.parameters()).device))
    if mode=='binomial':
        bind(m.model,4,heads,alpha)
    elif mode=='scale':
        # Equal parameter control. Scaling commutes with the sigmoid gate.
        bind(m.model,1,heads)
        for i,h in heads.items():
            a=m.model.layers[i].self_attn
            def rescale(mod,args,h=h,hd=a.head_dim):
                x=args[0]
                u=x[...,h*hd:(h+1)*hd]
                return (torch.cat((x[...,:h*hd],u+alpha.to(u.dtype)*u,x[...,(h+1)*hd:]),-1),)
            a.o_proj.register_forward_pre_hook(rescale)
    elif mode=='vanilla':
        bind(m.model,1,heads)
        alpha.requires_grad_(False)
    else:raise ValueError(mode)
    trainable={name:p for name,p in m.named_parameters() if p.requires_grad}
    if alpha.requires_grad:trainable['alpha']=alpha
    return trainable,alpha

def fit(data,heads,mode,seed,steps=500,extra=''):
    name=f'D-{mode}-{seed}'+extra
    out=ROOT/name;out.mkdir(exist_ok=True)
    if (out/'done.json').exists():return json.loads((out/'done.json').read_text())
    m=load()
    inputs=data.make(400000,[2,4],DEVICE)[0]
    with torch.no_grad():baseline=scores(m,data,inputs)
    torch.manual_seed(seed)
    trainable,alpha=attach(m,heads,mode)
    initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for k,p in trainable.items() if k!='alpha')).hexdigest()
    with torch.no_grad():
        torch.testing.assert_close(scores(m,data,inputs),baseline,rtol=0,atol=0)
    opt=torch.optim.AdamW(trainable.values(),lr=.0001,weight_decay=.01)
    info=dict(mode=mode,seed=seed,params=sum(p.numel() for p in trainable.values()),initial=initial,steps=steps,initial_logits_equal=True)
    print('D',name,info,flush=True)
    m.train()
    stream=hashlib.sha256()
    t0=time.monotonic()
    for i in range(steps):
        cap=(1,2,4,8)[min(3,i*4//steps)]
        g=random.Random(800000+seed*10000+i)
        opt.param_groups[0]['lr']=.0001*schedule(i+1,steps)
        opt.zero_grad(set_to_none=True)
        loss=0.
        for b in range(4):
            x,y,_,_=data.make(10000000+seed*100000+i*8+b*2,[g.randint(1,cap) for _ in range(2)],DEVICE)
            stream.update(x.cpu().numpy().tobytes());stream.update(y.cpu().numpy().tobytes())
            z=F.cross_entropy(scores(m,data,x),y)*.25
            z.backward();loss+=z.item()
        torch.nn.utils.clip_grad_norm_(list(trainable.values()),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%25==0 or i+1==steps:
            torch.cuda.synchronize()
            info.update(step=i+1,loss=loss,seconds=time.monotonic()-t0,alpha=alpha.item(),stream=stream.hexdigest())
            print(name,i+1,loss,alpha.item(),flush=True)
            atomic(out/'progress.json',info)
        if (i+1)%100==0 or i+1==steps:
            torch.save({n:p.detach().cpu() for n,p in trainable.items()},out/'adapter.tmp')
            (out/'adapter.tmp').replace(out/'adapter.pt')
    info['validation']=validate(m,data,out/'dev.npy',500000)
    atomic(out/'done.json',info)
    return info

def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    data=VT()
    heads=frozen(data)
    if not heads:
        atomic(ROOT/'D_skipped.json',{'reason':'head evidence failed independent confirmation'})
        print('D skipped: no confirmed head pair')
        return
    comparisons=[]
    for seed in (11,22,33):
        trio=[fit(data,heads,mode,seed) for mode in ('vanilla','binomial','scale')]
        a,b,c=trio
        assert a['initial']==b['initial']==c['initial'] and a['stream']==b['stream']==c['stream']
        assert a['params']+1==b['params']==c['params']
        slow,fast=sorted([a,b],key=lambda t:-t['seconds'])
        ratio=slow['seconds']/fast['seconds']
        if 1.02<ratio<=1.5:fast=fit(data,heads,fast['mode'],seed,round(500*ratio),'-time')
        elapsed=[slow['seconds'],fast['seconds']]
        comparisons.append(dict(seed=seed,times=elapsed,within_5pct=max(elapsed)/min(elapsed)<=1.05))
        atomic(ROOT/'time_pairs.json',comparisons)

if __name__=='__main__':main()
