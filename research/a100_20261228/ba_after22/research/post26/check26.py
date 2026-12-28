"""Offline checks for supervised links and job dispatch. No CUDA jobs or live results."""
import tempfile
from supervised26 import *
from core import VT
import runner26 as runner, stages26 as stages

def check_links():
    data=VT()
    for k in (1,8,12,32):
        row=pack(data,k,390000000)
        groups=right_edges(data,row['x'],row['q'])
        for u,t in groups:
            assert np.array_equal(np.take_along_axis(row['p'],u,axis=1),t)
        assert np.all(groups[1][1][::2]<=groups[1][0][::2])
        assert (groups[1][1][1::2]>groups[1][0][1::2]).any()
        assert np.all(groups[2][0]==groups[2][1])
    print("Causal supervision targets verified, D1 D8 D12 D32")
    torch.manual_seed(2026)
    for alpha in (0.,1.):
        setup26('raw',4,alpha,False)
        X.aux26=[]
        X.right26=[(torch.tensor([[u],[u]]),torch.tensor([[t],[t]])) for u,t in ((6,4),(4,1),(1,1))]
        X.right26[1][1][1,0]=5
        a=torch.randn(2,8,7,7,requires_grad=True)
        w=a.masked_fill(torch.ones(7,7,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        v=torch.randn(2,8,7,4)
        orig=(w@v).transpose(1,2).contiguous()
        out=[supervise26(i,orig,w,v) for i in (11,15)]
        for y in out:assert torch.equal(orig,y)==(alpha==0.)
        assert len(X.aux26)==6
        loss=torch.stack(X.aux26).mean()
        auxgrad=torch.autograd.grad(loss,a,retain_graph=True)[0]
        assert torch.isfinite(auxgrad).all() and auxgrad.abs().sum()>0 and auxgrad[1,:,4,:].abs().sum()==0
        (loss+sum(y.square().mean()for y in out)).backward()
        assert torch.isfinite(a.grad).all()
        idx=w[:,4].argmax(-1)
        for r in RS:
            torch.testing.assert_close(sparse(v[:,4],idx,r),polynomial(F.one_hot(idx,7).float(),v[:,4],r))
    print("identity, gradient, future masking and top1 equivalence verified")
def check_queue():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);runner.HERE=root
        runner.OUT=stages.OUT=root/'results';runner.OUT.mkdir()
        (root/'next.ready').touch()
        jobs=[]
        def mockjob(name,script,limit,**spec):
            jobs.append(name)
            folder=runner.OUT/name;folder.mkdir()
            put(folder/'spec.json',dict(name=name,script=script,**spec))
            assert (HERE/script).is_file()
            z=dict(init='same',stream='same',**spec)
            if name.startswith('2_'):
                z.update(short8=.95,train_seconds=50)
                r=16 if spec['method']=='B-lin' else 1
                rows=[dict(condition=f'{s}_r{r}',point='best',group=g,exact=.5,f1=.5)
                    for s in ('dev8_mix_0','dev8_mix_1','dev12_mix_0','new8_mix_0')for g in ('all','short','long')]
            elif name.startswith('3_'):
                z.update(passed=True);rows=[dict(acc=.99)]
            elif spec['phase']=='train':
                rows=[dict(loss=.1)]
            else:
                modes=choices() if name.startswith('1_') else choices()[:7]
                depths=[12] if spec['phase']=='select' else [16,32,*range(1,9)]
                rows=[dict(mode=m,r=r,order=o,depth=k,hash='match',acc=.9 if m=='top1' else .25,all4=.1)
                      for m,r in modes for o in ('direct','shuffle')for k in depths]
                z['conditions']=len(rows)
            table(folder/'metrics.csv',rows);put(folder/'done.json',z)
            return z
        runner.job=mockjob
        runner.log26=lambda msg: None
        runner.main()
        assert read(runner.OUT/'decision4.json')['eligible'] is False
        assert jobs[6]=='4_base_11' and jobs[33].startswith('2_') and jobs[69]=='3_d0_fixed_q1_11'
        assert [j[0] for j in jobs]==list('1'*6+'4'*27+'2'*36+'3'*24)
        assert read(root/'STATUS.json')['status']=='finished'
        for file in ('vt_paired','supervised_paired','maze_paired','tiny'):
            assert (runner.OUT/(file+'.csv')).stat().st_size>0
        print("Simulated order 1,4,2,3 with old gate false; summaries verified")
if __name__=='__main__':
    check_links();check_queue()
