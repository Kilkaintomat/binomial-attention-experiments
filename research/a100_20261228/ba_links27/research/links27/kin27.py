"""KIN split generation and double-precision CPU checks. No closed evaluations."""
import random,itertools,math,collections
import numpy as np
import torch
from torch.nn import functional as F
PEOPLE=30
RELS=('mother','father','brother','sister','son','daughter')
PERMS=list(itertools.permutations(range(5)))
INDEX={x:i for i,x in enumerate(PERMS)}
# Multiplication table for "apply a, then b".
MUL=np.array([[INDEX[tuple(b[j] for j in a)] for b in PERMS] for a in PERMS])
def family(g):
    # At most one son and daughter per couple, monogamous, no sibling couples.
    size=2*g.randint(4,15);edges=[[-1]*6 for _ in range(size)]
    width=g.randint(2,min(4,size//4));end=2*width
    couples=[(2*i,2*i+1) for i in range(width)]
    while end<size:
        g.shuffle(couples);width=min(len(couples),(size-end)//2)
        sons=[];daughters=[]
        for dad,mom in couples[:width]:
            boy,girl=end,end+1;end+=2
            for p in (dad,mom):edges[p][4:]=[boy,girl]
            edges[boy][:4]=[mom,dad,-1,girl];edges[girl][:4]=[mom,dad,boy,-1]
            sons.append(boy);daughters.append(girl)
        shift=g.randrange(1,width) if width>1 else 0
        couples=list(zip(sons,daughters[shift:]+daughters[:shift]))
    return edges
def query(g,d):
    for _ in range(80):
        a=family(g);n=len(a)
        for _ in range(48):
            u=start=g.randrange(n);word=[]
            for j in range(d):
                h=g.choice([k for k,v in enumerate(a[u]) if v>=0]);word.append(h);u=a[u][h]
            if u==start:continue
            if d==1:return a,start,[(word,u)]
            if len(set(word))==1:continue
            rev=word.copy()
            for _ in range(min(8,d*2)):
                g.shuffle(rev);v=start
                for h in rev:
                    v=a[v][h]
                    if v<0:break
                if v>=0 and v not in (start,u):
                    z=[(word,u),(rev,v)]
                    g.shuffle(z);return a,start,z
    raise RuntimeError('No valid paired KIN question')
def batch(seed,d,b,task,device='cpu',gold=False):
    if task!='KIN':
        g=np.random.default_rng(seed)
        x=g.integers(0,5 if task=='Z5' else 120,(b,d))
        if task=='Z5':y=x.sum(1)%5
        else:
            y=np.zeros(b,dtype=np.int64)
            for i in range(d):y=MUL[y,x[:,i]]
        return dict(x=torch.as_tensor(x+1,device=device),y=torch.as_tensor(y,device=device),d=d)
    g=random.Random(seed);assert b%2==0
    tokens=[];labels=[];orders=[];starts=[];graphs=[];sizes=[]
    for _ in range(b if d==1 else b//2):
        a,start,pair=query(g,d);n=len(a)
        names=g.sample(range(1,31),n);perm=g.sample(range(n),n);pos={v:k for k,v in enumerate(perm)}
        # Fixed slots for name and the six one-token fields. 31 denotes absent, 0 padding.
        facts=[];graph=[]
        for i in perm:
            facts.extend([names[i]]+[names[j] if j>=0 else 31 for j in a[i]])
            if gold:graph.append([pos.get(j,-1) for j in a[i]])
        for word,u in pair:
            tokens.append(facts+[0]*(7*(30-n))+[names[start]]+[32+j for j in word])
            starts.append(pos[start]);orders.append(word);labels.append(pos[u]);sizes.append(n)
            if gold:graphs.append(graph+[[-1]*6]*(30-n))
    fields=dict(x=tokens,y=labels,start=starts,word=orders,size=sizes)
    if gold:fields['graph']=graphs
    return dict(d=d,**{k:torch.tensor(v,device=device) for k,v in fields.items()})
def oracle_A(b):
    graph=b['graph'].transpose(1,2)
    return F.one_hot(graph.clamp_min(0),30).double()*(graph>=0).unsqueeze(-1)
def program(word):
    # Context supplies only the ordered relation IDs. Row feature j advances to j+1.
    n,d=word.shape
    out=torch.zeros(n,6,d+1,d+1,dtype=torch.float64)
    j=torch.arange(d)[None]
    out[torch.arange(n)[:,None],word,j,j+1]=1.
    return out
def rec(A,M,z,r,k=1.):
    for _ in range(r):
        z=.5*(z+((A@z.unsqueeze(-3))@M).sum(-3)/k)
    return z
def checks():
    torch.manual_seed(11);dtype=torch.float64
    a=torch.randn(2,6,6,dtype=dtype).softmax(-1);m=torch.randn(2,8,8,dtype=dtype)
    z=torch.randn(6,8,dtype=dtype);k=torch.linalg.matrix_norm(m,ord=2).sum()
    # The only explicit Kronecker matrix in this package.
    t=sum(torch.kron(v.T.contiguous(),u) for u,v in zip(a,m))/k
    I=torch.eye(48,dtype=dtype);err=0.
    proj=torch.stack([torch.diag(torch.arange(8)//4==h).double() for h in range(2)])
    for r in (1,2,4,8):
        out=rec(a,m,z,r,k)-z
        want=((torch.linalg.matrix_power(.5*(I+t),r)-I)@z.T.flatten()).view(8,6).T
        torch.testing.assert_close(out,want,rtol=1e-10,atol=1e-10)
        err=max(err,float((out-want).abs().max()))
        lin=torch.cat([sum(math.comb(r,j)*(torch.linalg.matrix_power(a[h],j)@p) for j in range(1,r+1))/(2**r-1) for h,p in enumerate(z.chunk(2,-1))],-1)
        raw=rec(a,proj,z,r,1.)-z
        torch.testing.assert_close(raw,(1.-2.**-r)*(lin-z))
        torch.testing.assert_close(raw/(1.-2.**-r)+z,lin)
        assert not torch.allclose(raw,lin)
    # Anna, Petya, Vera, Oleg, Galya. Condition the mixture on the three existing two-edge paths.
    G=torch.zeros(6,5,5,dtype=dtype)
    G[0,0,4]=G[2,0,1]=G[0,4,2]=G[2,4,3]=G[0,1,4]=1
    mix=(G[0]+G[2])/2;u=(mix@mix)[0]
    torch.testing.assert_close(u/u.sum(),torch.tensor([0.,0.,1/3,1/3,1/3],dtype=dtype))
    x=torch.zeros(5,3,dtype=dtype);x[0,0]=1.
    terminal=rec(G.transpose(-1,-2),program(torch.tensor([[0,2]]))[0],x,2)[:,-1]
    assert torch.equal(terminal.nonzero().flatten(),torch.tensor([3]))
    return dict(kron_error=err,projectors='pass after removing zero hop and matching residual, k=1',
                raw_identical=False,family='Oleg',mix=(u/u.sum()).tolist())
def oracle(count=128):
    rows=[]
    for d in range(1,9):
        b=batch(9900000+d,d,count,'KIN',gold=True)
        a=oracle_A(b);m=program(b['word'])
        x=torch.zeros(count,30,d+1,dtype=torch.float64)
        x[torch.arange(count),b['start'],0]=1
        k=torch.linalg.matrix_norm(m,ord=2).sum(1)[:,None,None]
        y=rec(a.transpose(-1,-2),m,x,d,k)[:,:,-1]
        assert torch.all((y>0).sum(1)==1)
        ok=y.argmax(1)==b['y']
        # Positive-hop B-lin per relation, averaged with order-invariant counts.
        t=x[:,:,0,None];v=t[:,None];u=0.
        for _ in range(d):
            w=a.transpose(-1,-2)@v
            v=.5*(v+w);u=.5*(u+w)
        p=((u.squeeze(-1)*F.one_hot(b['word'],6).double().mean(1)[:,:,None]).sum(1)/(1.-2**-d))
        lin=p.argmax(1)==b['y']
        if d>1:
            assert torch.equal(p[::2],p[1::2])
            assert (b['y'][::2]!=b['y'][1::2]).all()
        pair=lambda v:float(v.reshape(-1,2).all(1).double().mean()) if d>1 else None
        rows.append(dict(d=d,accuracy=float(ok.float().mean()),pair=pair(ok),linear=float(lin.float().mean()),linear_pair=pair(lin)))
    return rows
def audit():
    out=[]
    for d in range(1,6):
        b=batch(402899+d,d,512,'KIN')
        x=b['x'][:,:210].numpy();ans=b['y'].numpy();first=x[:,::7]
        freq=np.array([[np.count_nonzero(row==t) if t else -1 for t in labels] for row,labels in zip(x,first)])
        rules={'most':freq.argmax(1),'last':b['size'].numpy()-1,'first':np.zeros_like(ans),'query':b['start'].numpy(),
               'least':np.where(freq>0,freq,999).argmin(1)}
        z={k:float((v==ans).mean()) for k,v in rules.items()}
        assert max(z.values())<.5
        out.append(dict(depth=d,**z))
    return out
if __name__=='__main__':
    torch.set_num_threads(1)
    print(checks());print(audit());print(oracle())
