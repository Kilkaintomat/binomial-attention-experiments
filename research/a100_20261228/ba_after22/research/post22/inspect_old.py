from base import *
import torch,numpy as np
sys.path.insert(0,str(Path('follow').resolve()))
from data18 import make_text
from soft18 import Net
torch.set_num_threads(2);torch.manual_seed(11)
d=folder('B1_previous');cfg=dict(task='vt',length=544,dim=256,blocks=4,method='V0')
m=Net(cfg);rows=[]
for depth in [1,2,8]:
    x,y,source,_=make_text('vt',depth,31+depth,'direct',4,544)
    assert len(set(y.ravel()))==4 and (x[:,-1]==15).all()
    for j,row in enumerate(x):
        facts=row[row!=0][:-3].reshape(-1,4)
        assoc={int(a):int(b) for a,op,b,stop in facts}
        v=int(row[-2])
        assert source[j]==row.tolist().index(v)+2
        for k in range(depth+1):v=assoc[v]
        assert v==y[j,0]+16
    inputs=torch.as_tensor(x)
    with torch.no_grad():
        z=m(inputs)[0]
        assert z.shape==(4,1,4)
    pad=x[0]==0
    np.savetxt(d/f'mask_{depth}.csv',m.triangle[None,0:544,0:544][0].numpy().astype(int),fmt='%d',delimiter=',')
    rows.append(dict(depth=depth,tokens=x[0].tolist(),padding=pad.tolist(),n_pad=int(pad.sum()),label=int(y[0,0]),target=int(y[0,0])+16,pad_id=0,readout=543,readout_id=15,positions=list(range(544)),attention=f'mask_{depth}.csv',unmasked=True))
put(d/'examples.json',rows);finish(d,depths=[1,2,8],padding=[r['n_pad'] for r in rows],labels_verified=True)
print('original layout verified',read(d/'done.json'))
