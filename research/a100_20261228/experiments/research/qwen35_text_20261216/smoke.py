"""CPU checks only. Explicitly excludes final data."""
import torch,numpy as np, json
from model import Small,polynomial
from chains import Language,SIZES
from train import unpack
import math
torch.manual_seed(44)
torch.set_num_threads(3)
a=torch.randn(1,2,9,9,dtype=torch.float64).tril().softmax(-1)
v=torch.randn(1,2,9,4,dtype=torch.float64)
for r in (1,2,4,8):
    expected=sum(math.comb(r,i)*(torch.linalg.matrix_power(a,i)@v) for i in range(1,r+1))/(2**r-1)
    torch.testing.assert_close(expected,polynomial(a,v,r),atol=1e-12,rtol=1e-12)
print('polynomials PASS')
for task in ('maze',*SIZES):
    m=Small(SIZES.get(task,2),4)
    if task=='maze':
        with np.load('data/train.npz') as raw:
            u=[torch.from_numpy(raw[k][:2]) for k in ('text','y','record','read')]
        x,y,legal=unpack(u,slice(None),True)
        with torch.no_grad():
            pred=m(x,y.size(1),legal)
            alt=x.clone();alt[:,-1]=66
            torch.testing.assert_close(pred[:,:-1],m(alt,y.size(1),legal)[:,:-1],atol=1e-5,rtol=1e-4)
            assert not torch.equal(pred,m(x,y.size(1),None))
    else:
        samples=Language(task,11,800,2).rows(400)
        x=torch.tensor([i[0] for i in samples])
        y=torch.tensor([[i[1]] for i in samples])
        legal=None
    p=m(x,y.size(1),legal)
    loss=torch.nn.functional.cross_entropy(p.flatten(0,1),y.flatten())
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
    print(task, 'PASS', x.shape, p.shape)
