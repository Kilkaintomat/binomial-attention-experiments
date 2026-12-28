from small18 import *
import tempfile
unit()
torch.set_num_threads(2)
for task in ('vt','pronto','phop','two','step','nodes','masked','free'):
    cfg=dict(method='V0',dim=256,blocks=4,length=896 if task=='two' else 64 if task=='nodes' else 581 if task in MAZE else 544,task=task,seed=11,batch=4,steps=2,lr=.001)
    m=getnet(cfg,'cpu')
    opt=optimizer(m,.001,'cpu')
    data=train_batch(cfg,0,0,11)
    assert np.isfinite(update(m,opt,cfg,0,0,data,'cpu')[0])
    rows=evaluate(m,cfg,[12],1,1,4,0,Observer(),device='cpu')
    if task=='vt':evaluate(m,cfg,[16,32],1,1,4,5,Observer(),device='cpu')
    print(task, 'PASS', len(rows),flush=True)
