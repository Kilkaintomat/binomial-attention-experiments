from ladder import *
torch.set_num_threads(2)
for name in ('step','kron8','ov-lr'):
    d=Path('smoke')/name;d.mkdir(exist_ok=True)
    oracle(d,dict(method=name,level=1),'cpu')
    print(name,read(d/'done.json'),flush=True)
    model=Components(name)
    for lev in (2,3,4):
        pred,loss=model(rows('alternating',2,'shuffle',8,444),lev)
        loss.backward()
        assert torch.isfinite(loss)
