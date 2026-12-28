import json, torch, time
from pathlib import Path
from model import Model, Point, grid, polynomial

def checks(net,device,file):
    pts=grid()
    assert len(pts)==len(set(p.name for p in pts))==56
    assert len(grid(True))==9
    torch.manual_seed(2712)
    a=torch.rand(6,6,device=device).softmax(-1)
    v=torch.randn(6,8,device=device)
    for r in (2,4,8,16):
        explicit=((torch.eye(6,device=device)+a).matrix_power(r)-torch.eye(6,device=device))@v/(2**r-1)
        torch.testing.assert_close(explicit,polynomial(a,v,r),atol=2e-5,rtol=2e-5)
    ids=torch.tensor([[1,4804,10991,11223,19502]],device=device)
    if device=='cuda':ids=torch.cat([ids,torch.arange(64,device=device).view(1,-1)+100],1).repeat(2,1)
    result=[]
    for k in (1,2,3,4):
        ref=net.head(net.native(ids,k))
        if device=='cuda':net.ops.locked=True
        for pt in [Point('FULL',k),Point('FREEZE',k,k),Point('TAIL-A',k,0,'a'),Point('TAIL-A',k,0,'b')]:
            out=net.head(net.forward(ids,pt))
            diff=(ref-out).float()
            entry=dict(k=k,variant=pt.name,max_abs=diff.abs().max().item(),
                       relative=(diff.norm()/ref.float().norm()).item(),greedy=bool((ref.argmax(-1)==out.argmax(-1)).all()))
            result.append(entry)
            assert entry['greedy'] and entry['relative']<=(1e-4 if device=='cpu' else 1e-3),entry
        print('parity',k,result[-1],flush=True)
    ref=net.native(ids,4,True)
    y=net.forward(ids,Point('LASTKV',4))
    assert torch.equal(net.head(ref).argmax(-1),net.head(y).argmax(-1))
    for pt in [Point('FREEZE',2),Point('TAIL-A',2,2,'a'),Point('TAIL-AG',2,2,'b'),Point('TAIL-BIN',1,4,'a')]:
        assert torch.isfinite(net.forward(ids,pt)).all(),pt
    file.write_text(json.dumps(dict(device=device,backend=net.ops.backend,rows=result,lastkv=True),indent=2))
    print('parity OK',net.ops.backend,flush=True)
if __name__=='__main__':
    with torch.inference_mode():
        checks(Model('cpu'),'cpu',Path('logs/parity_cpu.json'))
