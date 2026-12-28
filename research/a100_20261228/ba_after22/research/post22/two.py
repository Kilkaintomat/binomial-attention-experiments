"""Two relations on eight nodes. Paired permutations share all facts."""
from base import *
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from soft22 import Net,Block,merge,poly
from train import schedule
from functools import lru_cache
CASES={'word':(1,2,3,4,5,6,10,11,12),'alternating':(1,2,3,8,16),'suffix':(1,2,3,4,5,6,16,32)}
def draw(seed,kind,k,order):
    g=random.Random(seed)
    names=g.sample(range(128,384),8);colors=g.sample(range(8),8)
    while True:
        maps=[g.sample(range(8),8),g.sample(range(8),8)]
        start=g.randrange(8)
        w=g.choices((0,1),k=k) if kind=='word' else [0,1]*k if kind=='alternating' else [0]*k+[1]
        def follow(a):
            v=start
            for r in a:v=maps[r][v]
            return colors[v]
        a=follow(w)
        if k==1 and kind=='word':break
        if len(set(w))<2:continue
        alt=w.copy();g.shuffle(alt)
        if follow(alt)!=a:break
    facts=[[names[i],2,16+colors[i],1] for i in range(8)]
    for i in range(8):
        for r in range(2):facts.append([5+r,names[i],7,names[maps[r][i]],1])
    if order=='shuffle':random.Random(seed+111).shuffle(facts)
    common=sum(facts,[])+[4,names[start]]
    words=[w] if len(w)==1 else [w,alt]
    return [(common+[5+r for r in seq]+[8],follow(seq),maps,colors,start,seq) for seq in words]
def rows(kind,k,order,n,seed):
    ans=[]
    for i in range(n):
        ans.extend(draw(seed+i,kind,k,order))
        if len(ans)>=n:break
    return tuple(map(np.asarray,zip(*ans)))
@lru_cache(128)
def val(kind,k,o):return rows(kind,k,o,256,801000000+100000*list(CASES).index(kind)+1000*k)
def step_ov(a,z,gamma):
    return a@torch.einsum('bgnd,gdhf->bhnf',z,gamma)
def step_kron(a,z,tau):
    # Shared 32 coordinates; state index is independent of the feature width.
    t=torch.einsum('bhij,bjzd->bhizd',a,z)
    return torch.einsum('bhizd,hsz->bisd',t,tau)
def shrink(l,r):
    # Exact norm on span(L,R), identity on its orthogonal complement.
    with torch.no_grad():
        q=torch.linalg.qr(torch.cat([l.float(),r.float()],1),mode='reduced').Q
        b=torch.eye(q.size(1),device=q.device)+(q.T@l.float())@(r.float().T@q)
        sigma=torch.linalg.matrix_norm(b,ord=2).clamp_min(1)
    return (torch.eye(l.size(0),device=l.device)+l@r.T)/sigma
def automaton(z):
    raw=z.sigmoid()
    return raw/raw.sum((0,2),keepdim=True).clamp_min(1)
def rotate(a,m,n):
    # Source feature axes by head, output axes by head.
    return m.view(8,n,8,n)
class Op(nn.Module):
    def __init__(self,method,d):
        super().__init__();self.method=method;self.d=d
        if method in ('ov-lr','Lm2','Lm4','extra-lr'):
            self.low=nn.Parameter(torch.zeros(d,16));self.high=nn.Parameter(torch.randn(d,16)*.02)
        if method=='ov-ladder':
            self.matrix=nn.Parameter(torch.randn(d,d)*.02)
            self.register_buffer('edges',torch.diag(torch.ones(7),1).repeat_interleave(d//8,0).repeat_interleave(d//8,1))
        if method.startswith('kron'):
            self.q=int(method[4:]);self.raw=nn.Parameter(torch.randn(8,self.q,self.q)*.02-4.)
            self.inp=nn.Linear(d,32,bias=False);self.read=nn.Linear(d,self.q,bias=False);self.out=nn.Linear(32,d,bias=False)
        if method=='step':
            self.initial=nn.Linear(d,64);self.gru=nn.GRUCell(32,64);self.e=nn.Parameter(torch.randn(32)*.02)
            self.gate=nn.Linear(64,8);self.beta=nn.Linear(64,1)
    def forward(self,b,x,opt,i):
        t=b.ln(x);h=self.d//8
        q=b.project(b.q,t,8);k=b.project(b.k,t,4).repeat_interleave(2,1)
        a=(q@k.transpose(-1,-2)/math.sqrt(h)).masked_fill(~opt['triangle'],-torch.inf).float().softmax(-1).to(q.dtype)
        v=b.values(t);r=opt['r'];m=self.method
        if m=='extra-lr':
            z=b.o(merge(a@v));z=z+F.gelu(z@self.high)@self.low.T
        elif r==1 or m=='kron1':
            z=b.o(merge(poly(lambda y:a@y,v,r)))
        elif m.startswith('kron'):
            tau=automaton(self.raw.float()).to(a.dtype)
            init=self.inp(t)[:,:,None,:]*F.one_hot(torch.tensor(0,device=x.device),self.q)[None,None,:,None].to(a.dtype)
            def step(y):return step_kron(a,y,tau)
            y=poly(step,init,r);u=self.read(t).softmax(-1)
            z=self.out((u[:,:,:,None]*y).sum(2))
        elif m=='step':
            g=self.initial(t[:,-1]);y=merge(v);seq=[];betas=[]
            for j in range(r):
                g=self.gru(self.e.expand(len(t),-1),g)
                w=self.gate(g).float().softmax(-1).to(a.dtype)
                y=torch.einsum('bh,bhij->bij',w,a)@y
                seq.append(y);betas.append(self.beta(g))
            w=torch.cat(betas,1).softmax(-1)
            z=b.o(torch.einsum('bt,btnd->bnd',w,torch.stack(seq,1)))
        else:
            if m=='ov-own':
                proj=b.v.weight.view(4,h,self.d).repeat_interleave(2,0).reshape(self.d,self.d)
                mat=b.o.weight.T@proj.T
            elif m=='ov-ladder':mat=self.matrix*self.edges
            else:mat=shrink(self.low,self.high)
            gamma=rotate(a,mat,h)
            z=b.o(merge(poly(lambda y:step_ov(a,y,gamma),v,r)))
        x=x+z
        return x+b.ff(b.ln2(x))
class Model(Net):
    def __init__(self,c):
        name=c['method'];special=name.startswith(('ov-','kron','Lm')) or name in ('extra-lr','step')
        super().__init__(dict(task='two',length=148,dim=c['dim'],blocks=c['blocks'],method='B-lin' if special else name))
        self.method=name
        if special:self.ops=nn.ModuleList(Op(name,c['dim']) for _ in range(2))
    def forward(self,x,r=1,l=1):
        if not hasattr(self,'ops'):return super().forward(x,r=r,loops=l)[0][:,0]
        n=x.shape[1];z=self.emb(x)+self.pos.weight[:n]
        opt=dict(observe=None,r=r,mask=None,causal=True,triangle=self.triangle[:n,:n],aux=[],valid=n)
        for i,b in enumerate(self.blocks):
            if i not in (2,3):z=b(z,opt,i);continue
            stride=int(self.method[-1]) if self.method.startswith('Lm') else r
            for j in range(0,r,stride):
                opt['r']=min(r-j,stride)
                z=self.ops[i-2](b,z,opt,i)
        return self.head(self.norm(z[:,-1])).float()
def check(dest):
    torch.set_num_threads(2);torch.manual_seed(11)
    def compare(step,shape):
        size=math.prod(shape);basis=torch.eye(size,dtype=torch.double).reshape(size,*shape)
        M=step(basis).reshape(size,size)
        x=torch.randn(1,*shape,dtype=torch.double)
        for r in (1,2,4,8):
            ref=x.flatten()@(torch.linalg.matrix_power(torch.eye(size)+M,r)-torch.eye(size))/(2**r-1)
            torch.testing.assert_close(poly(step,x,r).flatten(),ref,rtol=1e-8,atol=1e-9)
    a=torch.randn(1,2,3,3,dtype=torch.double).softmax(-1)
    g=torch.randn(2,2,2,2,dtype=torch.double)/3
    compare(lambda z:step_ov(a,z,g),(2,3,2))
    tau=automaton(torch.randn(2,2,2,dtype=torch.double))
    assert (tau.sum((0,2))<=1+1e-12).all()
    compare(lambda z:step_kron(a,z,tau),(3,2,2))
    v=torch.randn(1,2,3,2,dtype=torch.double)
    torch.testing.assert_close(step_ov(a,v,torch.eye(4,dtype=torch.double).reshape(2,2,2,2)),a@v)
    gamma=shrink(torch.randn(32,16),torch.randn(32,16))
    assert torch.linalg.matrix_norm(gamma,ord=2)<1.0001
    # Anna -> mother -> Oleg, with a distractor from the reversed word.
    M=torch.zeros(4,4);B=torch.zeros_like(M)
    M[0,1]=1;B[1,2]=1;B[0,3]=1;M[3,1]=1
    assert (M@B)[0].tolist()==[0,0,1,0] and (B@M)[0].argmax()==1
    for m in ['ov-lr','ov-own','ov-ladder','kron1','kron8','kron32','step','Lm2','Lm4','extra-lr']:
        torch.manual_seed(17)
        cfg=dict(method=m,dim=32,blocks=4)
        model=Model(cfg);base=Model(dict(cfg,method='B-lin'))
        base.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('ops.')})
        x=torch.tensor(rows('alternating',2,'direct',2,123)[0])
        torch.testing.assert_close(model(x,1),base(x,1),atol=3e-5,rtol=3e-5)
        if m in ('ov-lr','kron1'):
            torch.testing.assert_close(model(x,4),base(x,4),atol=3e-5,rtol=3e-5)
        y=model(x,4);assert y.isfinite().all();y.square().mean().backward()
    put(dest/'checks.json',dict(kron=True,ov=True,family='Олег',identity=True,norm=True))
    finish(dest,passed=True)
def calc(pred,labels):
    hits=pred==labels
    return float(hits.mean()),float(hits.reshape(-1,2).all(1).mean()) if len(hits)>1 else None
@torch.no_grad()
def assess(net,r,l,short=False):
    net.eval();out=[]
    for fmt,ks in CASES.items():
        for k in ks:
            if short and (fmt!='word' or k not in (1,2,10)):continue
            for order in ['direct','shuffle']:
                x,y,*_=val(fmt,k,order)
                z=torch.as_tensor(x,device='cuda')
                preds=torch.cat([net(b,r,l).argmax(-1) for b in z.split(32)]).cpu().numpy()
                acc,pair=calc(preds,y)
                out.append(dict(family=fmt,k=k,order=order,r=r,L=l,acc=acc,pair=None if fmt=='word' and k==1 else pair,n=len(y),sha=digest(x,y)))
    net.train();return out
def fit(dest,c):
    seed=c['seed'];steps=c['steps'];method=c['method'];torch.manual_seed(seed)
    m=Model(c).cuda()
    init=digest(*(p.detach().cpu().numpy() for n,p in m.named_parameters() if not n.startswith('ops.')))
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,fused=True)
    start=0;stream='0'*64;trace=[];elapsed=0.;ck=dest/'resume.pt'
    if ck.exists():
        a=torch.load(ck,weights_only=False,map_location='cpu');m.load_state_dict(a['m']);opt.load_state_dict(a['opt'])
        start,stream,trace,elapsed=a['state']
    t=time.monotonic()
    for i in range(start,steps):
        rng=random.Random(seed*100000+i)
        fmt=list(CASES)[i%3];k=rng.randint(1,3 if fmt=='alternating' else 6)
        x,y,*_=rows(fmt,k,rng.choice(['direct','shuffle']),32,10**9+seed*10**7+i*40)
        stream=digest(bytes.fromhex(stream),x,y)
        r=rng.choice((2,4,8));l=rng.randint(1,4)
        opt.param_groups[0]['lr']=.0003*schedule(i+1,steps)
        opt.zero_grad(set_to_none=True)
        z=m(torch.as_tensor(x,device='cuda'),r,l if method=='L' else 1)
        loss=F.cross_entropy(z,torch.as_tensor(y,device='cuda'));loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        j=i+1
        if j%100==0 or j==1:
            trace.append(dict(step=j,loss=float(loss.detach()),seconds=elapsed+time.monotonic()-t))
            put(dest/'progress.json',trace[-1]);table(dest/'trace.csv',trace)
        if j%1000==0 or j==steps:save(ck,dict(m=m.state_dict(),opt=opt.state_dict(),state=(j,stream,trace,elapsed+time.monotonic()-t)))
    save(dest/'model.pt',m.state_dict())
    if method.startswith('kron'):
        for i,op in enumerate(m.ops):
            np.save(dest/f'tau_{i}.npy',automaton(op.raw.detach()).cpu().numpy())
    grid=[(1,l) for l in (1,2,4,8)] if method=='L' else [(1,1)] if method in ('V0','V0+','extra-lr') else [(r,1) for r in (1,2,4,8,16,32,64)]
    scores=[];choice=[]
    for r,l in grid:
        rs=assess(m,r,l,True);scores.extend(rs)
        choice.append((next(row['pair'] for row in rs if row['order']=='direct' and row['k']==10),-r,-l))
    table(dest/'grid.csv',scores)
    _,r,l=max(choice)
    full=assess(m,-r,-l);table(dest/'metrics.csv',full)
    passed=all(row['acc']>=.9 for row in full if row['family']=='word' and row['k']<=2)
    finish(dest,passed=passed,init=init,stream=stream,steps=steps,r=-r,L=-l)
if __name__=='__main__':
    d,c=args()
    if c['mode']=='unit':check(d)
    elif c['mode']=='oracle':
        from ladder import oracle
        oracle(d,c)
    else:fit(d,c)
