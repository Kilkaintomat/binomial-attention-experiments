from small22 import *
from pathlib import Path
import sys
torch.set_num_threads(2)
for task in ['vt','step','two']:audit_task(task)
for task in ('vt','step','two','fullvt','clutrr','masked','free','pronto','phop','nodes'):
    pad='compact' if task in ('vt','step','two') else 'dense'
    n={'nodes':64,'two':1152,'masked':581,'free':581,'phop':512,'pronto':512}.get(task,544)
    cfg=dict(seed=11,steps=12000,lr=.001,task=task,dim=64,blocks=4,batch=4,length=n,method='B-lin',padding=pad)
    for d in ([8] if task in MAZE else [2,3,4] if task=='clutrr' else [1,2,8,12,16] if task=='two' else [1,2,8,12,16,32]):
        x,y,src,legal=prepare(validation(task,d,orders(task)[0],4,n,6),cfg,'cpu')
        if task=='fullvt':assert (x[torch.arange(len(x)),src-2]==x[:,-2]).all()
        m=getnet(cfg,'cpu')
        obs=Observer();obs.set(task,d,x,src,legal)
        with torch.no_grad():
            z,_=m(x,src,legal,r=2,observe=obs)
            assert torch.isfinite(z).all() and z.shape[:-1]==y.shape
    data=train_batch(cfg,1,2,11)
    print('DATA',task,n,'ok')
    if task!='vt':continue
    for mode in ('V0','V0+','L','B-MLP','B-lin','B-ov','extra','T','H','O','E'):
        c=dict(cfg,method=mode)
        m=getnet(c,'cpu'); opt=optimizer(m,c['lr'],'cpu')
        print(mode,update(m,opt,c,42,2,data,'cpu'))
    x,y,src,legal=prepare(data,cfg,'cpu')
    for mode in ('no_sink','top1','top4','top16','mixture','oracle'):
        m=getnet(cfg,'cpu')
        for b in m.blocks[2:4]:b.mode=mode
        assert torch.isfinite(m(x,src,legal,4)[0]).all()
from hybrid22 import Hybrid
for task in ('fullvt','clutrr','masked','step','phop','pronto'):
    n=581 if task=='masked' else 544
    cfg=dict(seed=11,steps=12000,lr=.001,task=task,dim=128,blocks=8,batch=4,length=n,method='B-lin',arch='hybrid',padding='dense')
    m=getnet(cfg,'cpu');x,y,src,legal=prepare(train_batch(cfg,0,0,11),cfg,'cpu')
    z,_=m(x,src,legal,2)
    assert torch.isfinite(z).all() and z.shape[:-1]==y.shape
    print('HYBRID',task)
from vtextra import VT
from matrix22 import dataset
for path in ['pretrained','weights/17b','weights/4b']:
    obj=VT(path)
    row=dataset(obj,16)
    print(path,row['x'].shape)
    if path=='pretrained':assert digest(row['x'],row['y'],row['p'])==read('../qwen_followup_20261218/results/20261218_0/oracle/done.json')['splits']['16']
print('ALL OK')
