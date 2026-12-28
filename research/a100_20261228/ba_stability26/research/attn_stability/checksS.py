from measureS import *
from core import VT
from smallR import make,forward
from mazeR import build
import tempfile
def checks(root):
    torch.manual_seed(26);torch.set_num_threads(2)
    for dep in (4,8):
        x,y,_,_=vt_examples(dep,8)
        for data in [VT(),VT(Path('weights/17b'))]:
            tok,q=vt_qwen(data,x)
            assert data.enc(data.decode(tok[0].tolist()))==tok[0].tolist()
            for row,yy in zip(tok,y):
                a={row[j]:row[j+2]for j in range(len(data.start),len(data.start)+528,4)}
                v=row[q]
                for _ in range(dep+1):v=a[v]
                assert v==data.options[yy]
    print('Qwen templates and shared labels verified')
    ck=root/'train';ck.mkdir()
    train_graph(ck,dict(seed=11,steps=2),'cpu',True)
    for kind in ('graph','text','vt'):
        c=dict(family=kind,T=2,task='maze8'if kind!='vt'else 'd4',depth=4,weight=ck/'model.pt')
        m=restore(c,'cpu') if kind=='graph'else build('masked','L','cpu',2)if kind=='text'else make(dict(kind='masked',method='L'),'cpu')
        m=m.eval()
        d=root/kind;d.mkdir()
        with torch.no_grad():
            b=inputs(c,'cpu',8)
            if kind=='vt':
                native=forward(m,(b['x'].numpy(),b['y'].numpy(),b['ptr'].numpy()),'cpu','L',loops=2)
            elif kind=='text':
                native=m(dict(**b,pad=False),1)
            else:native=m(b,2)
            z,mask,layers=prepare_loop(m,b,kind)
            for _ in range(2):
                for i in layers:z=unroll(m.blocks[i],z,mask)[0]
            torch.testing.assert_close(decode(m,b,kind,z),native,atol=2.e-5,rtol=1.e-4)
        measure(d,c,'cpu',8,m)
        for a in rows(d/'accuracy.csv'):
            if a['T']==a['m']:assert float(a['loss_pp'])==0.
        for a in rows(d/'attention.csv'):
            assert 0<=float(a['tv'])<=1.00001
        print(kind,'native agreement, attention archive and m=T checks passed')
    a=torch.rand(3,8,7,7).softmax(-1);v=torch.rand(3,8,7,5)
    torch.testing.assert_close(polynomial(a,v,4),(torch.linalg.matrix_power(torch.eye(7)+a,4)-torch.eye(7))@v/15)
    print('positive hop recurrence verified')
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as tmp:checks(Path(tmp))
