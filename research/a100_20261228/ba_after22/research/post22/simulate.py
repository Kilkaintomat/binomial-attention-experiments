"""Test the dispatcher with synthetic returns. No network calls or model imports."""
from base import *
import tempfile
import campaign as q,smallplan as sp,debugplan as dbg,report as rpt
def trial(fail):
    called=[]
    def fake(name,file,estimate,limit=None,**cfg):
        assert (root/file).is_file(),file
        called.append(name);d=folder(name)
        put(d/'spec.json',cfg)
        good=not fail
        out=dict(passed=good,stream='same',exact8=.99,exact12=.22 if good else .02,top=[[.4,3,7]],steps=1,bounds=[4000,8000],one=.2,d12=.2,best=dict(alpha=.1,top=1,sink=False,r=8,group='L11H1'),sstar=.9,oracle={'d32':.99 if good else .4},causal=dict(shuffle8=.25,shuffle16=.25,shuffle32=.25),direct=.9)
        put(d/'done.json',out)
        return out
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        put('clock.json',dict(end=time.time()+96*3600));put('B_end.json',{'done':1});put('B2.json',{'ok':1})
        for k in (q,sp,dbg):k.run=fake
        fake('Btrial','tiny.py',1,dim=256,blocks=4,lr=.001)
        if not fail:put('B6.json',dict(pick='Btrial'))
        a=folder('A4_new')
        table(a/'heads.csv',[dict(layer=11,head=1,order='direct',depth=1,kind=h,argmax=.7) for h in 'qc'])
        put(a/'12_direct.json',dict(metric=dict(acc=.3)))
        q.main()
        if Path('errors.log').exists():raise ValueError(Path('errors.log').read_text())
        print('simulated',len(called),called[-3:])
        assert 'D_train_33' in called and 'G_f4_71' in called
        for k in ('E3_33','F1_B-MLP_33','F2_kron32_33','G_free_B-lin_33'):assert (k in called)!=fail
        os.chdir(root)
root=Path.cwd()
trial(False);trial(True)
