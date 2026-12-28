"""Sparse exact row map with one outgoing arc per assignment. Neutral rows are identity."""
from common18 import *
import numpy as np
DS=(*range(1,9),12,16,32)
POWERS=(1,2,4,8,16,32,64)
PILOT=Path('../qwen35_text_20261216/runs/transfer/D-vanilla-11')
SELECT={15:5,11:4}
def matrix(data,seed,d,shuffle):
    x,y,q,locs=data.row(seed,d,shuffle)
    p=np.arange(len(x),dtype=np.int32)
    left=range(len(data.start),len(data.start)+4*132,4)
    pointers={x[i]:i+2 for i in left}
    assert len(pointers)==132 and len(x)>528
    colors=[]
    for i in left:
        p[i]=i+2
        if x[i+1]==data.assign[0]:
            assert x[i+2] in data.options;colors.append(i+2)
        else:
            assert x[i+1]==data.copy[0]
            p[i+2]=pointers[x[i+2]]
    assert len(colors)==4 and pointers[x[q]]==locs[0]
    out=[]
    for pos in locs:
        z=x.copy();z[q]=x[pos-2]
        ptr=p.copy();ptr[q]=pos
        k=q
        for _ in range(d+1):k=ptr[k]
        assert k in colors
        label=data.options.index(x[k])
        out.append((z,label,ptr,colors,q,pos))
    assert out[0][1]==y and sorted(t[1] for t in out)==[0,1,2,3]
    return out

def dataset(data,d,base=500000):
    # First 64 reproduce the pilot questions. Each of the 128 graphs has four counterfactual queries.
    groups=[matrix(data,base+1000*d+i,d,bool(i%2)) for i in range(128)]
    rows=[g[j] for j in range(4) for g in groups]
    x,y,ptr,colors,q,src=map(np.asarray,zip(*rows))
    assert len(set(q))==1 and x.shape==(512,len(rows[0][0]))
    return dict(x=x,y=y,p=ptr,colors=colors,q=int(q[0]),src=src)
def check():
    from probe_data import VT
    import math,torch
    from model import polynomial
    data=VT();rows=[];hashes={};t0=time.monotonic()
    for d in DS:
        pack=dataset(data,d);x,y,p,c,q,src=[pack[k] for k in ('x','y','p','colors','q','src')]
        hashes[d]=digest(x,y,p)
        # Exact evolution under sparse A. Verify against the dense operator on the reachable subspace.
        for absorbing in [True,False]:
            arr=np.zeros((len(y),x.shape[1],4),np.float64)
            ix=np.arange(len(y))
            for col in range(4):arr[ix[:,None],c,col]=(x[ix[:,None],c]==data.options[col])
            z=arr;u=np.zeros_like(arr)
            for r in range(1,65):
                v=z[ix[:,None],p]
                if not absorbing:v[ix[:,None],c]=0.
                z=(z+v)*.5;u=(u+v)*.5
                if r not in POWERS:continue
                out=u[:,q]/(1.-2.**-r)
                coeff=sum(math.comb(r,k) for k in range(d+1,r+1) if absorbing or k==d+1)/(2**r-1)
                np.testing.assert_allclose(out,np.eye(4)[y]*coeff,rtol=1.e-10,atol=1.e-15)
                idx=[q]
                for _ in range(d+1):idx.append(int(p[0,idx[-1]]))
                a=torch.zeros(len(idx),len(idx),dtype=torch.float64)
                a[range(len(idx)-1),range(1,len(idx))]=1
                a[-1,-1]=float(absorbing)
                ref=polynomial(a,torch.from_numpy(arr[0,idx]),r)[0].numpy()
                np.testing.assert_allclose(ref,out[0],rtol=1e-10,atol=1e-15)
                for off,order in enumerate(('direct','shuffle')):
                    sl=slice(off,None,2)
                    hit=out[sl].argmax(1)==y[sl]
                    support=out[sl].sum(1)>0
                    rows.append(dict(depth=d,order=order,n=len(hit),absorbing=int(absorbing),r=r,
                        accuracy=float(hit.mean()),nonzero=float(support.mean()),correct_mass=float(coeff)))
                    if absorbing and d in (16,32) and r>=2*d:assert hit.all() and support.all()
        print('oracle',d,hashes[d][:10],flush=True)
    dest=output();table(dest/'oracle.csv',rows)
    put(dest/'done.json',dict(passed=True,splits=hashes,seconds=time.monotonic()-t0,rows=len(rows),accuracy_D16_D32=1.0))
if __name__=='__main__':check()
