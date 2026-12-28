from bigR import *
from kronR import tests
from core import VT
def vt_checks():
    tests()
    data=VT()
    for seed in SEEDS:
        for dep in range(1,9):
            for k in ('train','e_train'):sample(data,dep,k,seed)
    for dep in (1,12,16,32):
        row=sample(data,dep,'valid',11)
        bad=permuted(row,data,dep)
        assert (bad[:,row['q']]!=row['p'][:,row['q']]).mean()>.5
        tar,labels=train_targets(data,row['x'],row['q'],[dep]*512,'cpu')
        assert np.array_equal(labels.numpy(),np.asarray(data.options)[row['y']])
    print('sample and permutation OK')



def small_checks():
    from smallR import run,masked_batch
    import tempfile
    for dep in (1,8,32):
        x,y,p=masked_batch(3111,64,(dep,dep),True)
        ix=np.arange(len(y));u=ix*0+x.shape[1]-2
        for _ in range(dep+1):u=p[ix,u]
        assert np.array_equal(x[ix,u]-16,y)
    with tempfile.TemporaryDirectory() as tmp:
        for i,c in enumerate([dict(kind='ar',method='two',n=8,values=16),dict(kind='ar',method='full',n=4,values=4),dict(kind='short',method='V0',questions=4,names='random',depth=1),dict(kind='masked',method='B-lin'),dict(kind='masked',method='L')]):
            d=Path(tmp)/str(i);d.mkdir()
            run(d,dict(**c,seed=11,steps=2),'cpu',True)
            assert read(d/'done.json')
    print('small-model checks OK')



def maze_checks():
    import tempfile,mazeR as m
    m.RUN.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        m.audit(d)
        print('graph reconstruction, renaming, mask and targets OK')
        for method in ('L','V0+','B-lin'):
            net=m.build('masked',method,'cpu',3)
            batch=m.prepare('dev8',np.array([0]),'mix',False,'masked',10,'cpu')
            logits,loss=m.get(net,batch,2 if method=='B-lin' else 1)
            assert logits.shape==(1,64,2)
            loss.backward()
            print(method,len(net.blocks),float(loss.detach()))



if __name__=='__main__':
    if len(sys.argv)>1:
        dest,_=jobargs();tests();done(dest,cpu=True)
    else:
        vt_checks();small_checks();maze_checks()

def gradcheck():
    from types import SimpleNamespace
    torch.manual_seed(7)
    layers=[SimpleNamespace(self_attn=True) if i%4==3 else SimpleNamespace() for i in range(24)]
    model=SimpleNamespace(model=SimpleNamespace(layers=layers))
    n=11;X.q=9
    X.old=torch.arange(n)[None].repeat(2,1);X.old[:,9]=6;X.old[:,6]=2
    X.ptr=X.old.clone();X.bad=X.ptr;X.causal=True
    X.right=route(X.old,X.q,1);X.z=route(X.old,X.q,2)
    X.targets=[(X.right[:,i:i+1],X.right[:,i+1:i+2])for i in (0,1)]
    X.machine=Machine(4);X.hidden={i:torch.randn(2,n,4)for i,h in FIXED}
    for mode in ('plain','top1','raw','left','right','wrong','mix','kron','open'):
        alpha=torch.nn.Parameter(torch.zeros(()) if mode=='raw' else torch.ones(()))
        setup(model,FIXED,mode,4,alpha,watch=True,supervise=mode=='raw',exclude=mode=='top1')
        inp=torch.randn(2,8,n,n,requires_grad=True)
        a=inp.masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        v=torch.randn(2,8,n,4);o=(a@v).transpose(1,2).contiguous()
        values=[change(i,o,a,v) for i in X.heads]
        if mode=='raw':assert all(torch.equal(x,o)for x in values) and len(X.losses)==4
        (sum(x.square().mean()for x in values)+sum(X.losses)).backward()
        assert len(headrows(1,'direct','train',2))==192
        assert torch.isfinite(inp.grad).all()
        if mode=='raw':assert alpha.grad.abs()>0
    print('all attention hooks, 48 heads, gradients and identity OK')
