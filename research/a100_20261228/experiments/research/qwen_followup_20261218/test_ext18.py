from large18 import *
from soft18 import Net
import composition18,small18,sequence18,bench18
from model import Small
torch.set_num_threads(2)
data=VT();stream=hashlib.sha256()
for i in range(500):
    g=random.Random(800000+11*10000+i)
    cap=(1,2,4,8)[min(3,i*4//500)]
    for b in range(4):
        x,y,q,_=data.make(10000000+11*100000+i*8+b*2,[g.randint(1,cap) for _ in range(2)],'cpu')
        stream.update(x.numpy().tobytes());stream.update(y.numpy().tobytes())
print('replayed training SHA',stream.hexdigest())
assert stream.hexdigest()==read(PILOT/'done.json')['stream']
print('few shot prefix',len(demonstration(data)))
for task in ('vt','two'):
    cfg=sequence18.cfg(1,task,'B-ov',0);cfg['dim']=64
    net=small18.getnet(cfg,'cpu')
    x=small18.make_text(task,4,114,'direct',4,320)[0]
    with torch.no_grad():
        vals=composition18.compute(net,task,4,torch.from_numpy(x[:2]),2)
        assert all(torch.isfinite(y).all() for y in vals)
    print(task, 'composition PASS')
m=Small(4).requires_grad_(False)
model=SimpleNamespace(model=m.body,named_parameters=m.named_parameters)
params=adapters(model,'2b')
C.heads={3:[0,1],7:[2]};C.alpha=torch.nn.Parameter(torch.tensor(.1))
z=m(torch.randint(10,350,(2,64)))
z.sum().backward()
assert C.alpha.grad is not None
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
print('all-attention + GDN adapter and alpha gradient PASS',len(params))
