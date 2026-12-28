"""Check analysis, scheduling and log likelihood independently of any real GPU measurements."""
import tempfile, os, numpy as np, torch, json
from pathlib import Path
from types import SimpleNamespace
import evaluate as e
import summarize as s
import diagnostics as dg
from model import grid

def run():
    assert not torch.cuda.is_available()
    def ping(*args):pass
    for short,n in ((True,9),(False,56)):
        pts=grid(short)
        assert len(set(e.schedule(pts)))==16*n
        assert [p.name for p in pts[:5]]==s.FULL+['LASTKV(4)']
    fake=SimpleNamespace(device='cpu',forward=lambda x,p:x[:,:,None].float().expand(-1,-1,3072),head=lambda x:torch.cat((x[:,:1],-x[:,:1],0*x[:,:1]),1))
    score=e.choices(fake,grid()[0],[[[1],[[0],[1]],0],[[1],[[0,0]],0]],ping,2)
    assert score[0].tolist()==[1,1]
    bp=e.bpb(fake,grid()[0],dict(ids=np.ones((4,8),dtype=np.int32),sizes=np.ones(4)*7),ping,4)
    assert len(bp[0])==4
    vt=e.vt(fake,grid()[0],dict(rows=[([1],0),([2],0)],colors=[0,1]),ping,2)
    assert list(vt[0])==[1,1]
    datasets=e.inputs()
    assert all(len(datasets[ds])==1000 for ds in e.TASKS[-5:])
    with tempfile.TemporaryDirectory() as tmp:
        s.O=Path(tmp)
        (s.O/'paired').mkdir()
        rows=[]
        for p in grid():
            time_ms=10*p.k if p.family=='FULL' else 25.
            rows.append(dict(point=p.name,batch=1,length=1024,median_ms=time_ms))
            val=1-.1*p.k if p.family=='FULL' else .71
            np.savez(s.O/'paired'/(p.name+'__bpb1024.npz'),np.ones(100)*val,np.ones(100))
        dg.write(s.O/'timing.csv',rows)
        s.report('smoke')
        assert json.loads((s.O/'stage17.json').read_text())['eligible_17_2_17_3']
        assert len(list(s.O.glob('*.svg')))==1
        assert len((s.O/'quality.csv').read_text().splitlines())==57
        print('reporting and interpolation OK')
        old=Path.cwd()
        try:
            os.chdir(tmp)
            data=Path('data');data.mkdir()
            (data/'vt.json').write_text(json.dumps(dict(sets={k:[[[1,2,3],0]]*4 for k in ('probe4','probe8')})))
            np.savez(data/'diag.npz',ids=np.ones((4,3),dtype=np.int32))
            def do_probe(x,p,probe):
                xx=torch.ones((12,8))
                for i in range(4):
                    a={k:torch.eye(3).expand(4,24,3,3) for k in (19,26,33)}
                    probe(i,xx,2*xx,a,xx,dict(mlp=xx*.5,linear_attention=xx*.5,full_attention=xx*0))
            fake.forward=do_probe;fake.att_layers=(19,26,33)
            assert not dg.diagnostic(fake,s.O,ping)
        finally:os.chdir(old)
    print('CPU suite OK')

if __name__=='__main__':run()
