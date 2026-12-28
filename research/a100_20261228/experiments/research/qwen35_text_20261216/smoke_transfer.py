from transfer import Adapter,attach
from model import Small,bind
import torch
from types import SimpleNamespace
torch.set_num_threads(2)
torch.manual_seed(779)
x=torch.randint(1,500,(2,65))
for mode in ('vanilla','binomial','scale'):
    net=Small(4).requires_grad_(False)
    before=net(x)
    trained,alpha=attach(SimpleNamespace(model=net.body,named_parameters=net.named_parameters,parameters=net.parameters),{3:1,7:3},mode)
    after=net(x)
    torch.testing.assert_close(before,after,atol=0,rtol=0)
    after.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trained.values())
    if mode!='vanilla':assert alpha.grad.abs()>0
    q=net.body.layers[3].self_attn.q_proj
    with torch.no_grad():
        q.up.weight.normal_()
        z=torch.randn(1,9,128)
        delta=(q(z)-q.base(z)).view(1,9,4,64)
        assert delta[...,:32].abs().max()>0 and delta[...,32:].count_nonzero()==0
    print(mode, 'PASS zero-init, gate, gradient')
