from common18 import *
import small18 as sm,sequence18 as seq
import torch
torch.set_num_threads(2)
base=Path('journal/mini')/str(time.time_ns())
ref=sm.evaluate
def tiny(m,cfg,depths,r,l,n,domain=0,observe=None,length=None,device='cpu'):
    if cfg['task'] not in sm.MAZE and 32 not in depths:depths=list(depths)[:1]
    return ref(m,cfg,depths,r,l,4,domain,observe,length,'cpu')
sm.evaluate=tiny
for mode in ('V0','B-lin'):
    d=base/mode;d.mkdir(parents=True)
    spec=seq.cfg(1,'vt',mode,0);spec.update(dim=32,steps=2,batch=4)
    if mode=='B-lin':
        spec.update(reference=str(base/'V0'),bounds=read(base/'V0/done.json')['bounds'])
    sm.small(spec,d,'cpu')
    print(mode,read(d/'done.json')['stream'],flush=True)
d=base/'V0'
orig=read(d/'done.json');spec=seq.cfg(1,'vt','V0',0);spec.update(dim=32,steps=2,batch=4)
sm.small(spec,d,'cpu')
assert read(d/'done.json')['stream']==orig['stream']
print('PASS digest, validation, checkpoint, resumed stream')
