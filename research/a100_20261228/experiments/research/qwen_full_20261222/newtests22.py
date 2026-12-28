from small22 import *
from full22 import traincfg
for task in ['masked','free','doors']:
    for side in (8,12):
        n=5+9*side**2
        x,y,s,m=validation(task,side,'native',4,n,12 if side==12 else 2)
        with np.load(f'../qwen35_text_20261216/data/dev{side}.npz') as orig:
            assert np.array_equal(x,orig['compact' if task=='doors' else 'text'][:4]),task
            assert np.array_equal(y,orig['y'][:4])
        conf=traincfg('valid',task,'B-lin',arch='hybrid')
        print(task,side,x.shape,flush=True)
        model=getnet(conf,'cpu')
        rows=evaluate(model,conf,[side],2,1,2,12 if side==12 else 2,device='cpu')
        assert rows[0]['depth']==side and len(rows)==2
        print('OK',task,side)
for task in ('vt','nodes','fullvt','step','two'):
    cfg=traincfg('valid',task,'B-lin')
    cfg.update(dim=32,batch=4)
    m=getnet(cfg,'cpu')
    opt=optimizer(m,.0003,'cpu')
    for i in range(3):update(m,opt,cfg,i,i,train_batch(cfg,i,i,11),'cpu')
    if task=='vt':
        for b in m.blocks[2:4]:b.mode='oracle_causal'
    assert len(evaluate(m,cfg,[1,2],2,1,4,device='cpu'))
    print('OK',task)
print('ALL OK')
