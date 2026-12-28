import transfer as tr
import torch
torch.set_num_threads(3)
tr.DEVICE='cpu'
m=tr.load()
vt=tr.VT()
x,_,_,_=vt.make(800,[3],'cpu')
x=x[:,:32]
with torch.no_grad():reference=tr.scores(m,vt,x)
params,alpha=tr.attach(m,{19:2,23:4},'binomial')
logits=tr.scores(m,vt,x)
torch.testing.assert_close(reference,logits,rtol=0,atol=0)
logits.sum().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
assert alpha.grad.abs()>0
print('PASS: actual 2B short CPU input, exact logits, gradient',float(alpha.grad),sum(p.numel() for p in params.values()))
