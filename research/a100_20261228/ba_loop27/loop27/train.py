from .base import *
from .evalmaze import run_group, budget
from maze_transfer.train import DeviceData,validation
from transport_reasoning.training import atomic_checkpoint
from loop27.er import training as ertrain, config as ec, model as em
from loop27.er.data import Dataset
from dataclasses import dataclass,replace

@functools.lru_cache(maxsize=1)
def resident():
    return DeviceData('train8',10000,DEV,False),DeviceData('val8',1000,DEV,False)
def train(m,s,lr,label,steps=30000,cap=None,tiny=False):
    c=config(m,s,lr);path=OUT/'train'/label/str(s)
    path.mkdir(exist_ok=True,parents=True)
    spec=dict(model=m,config=c.dict(),max_updates=steps,active_seconds=cap,smoke=tiny)
    if (path/'spec.json').exists():assert read(path/'spec.json')==spec
    put(path/'spec.json',spec)
    if (path/'result.json').exists():
        rec=read(path/'result.json');assert rec['sha']==sha(path/'best.pt')
        return path/'best.pt'
    print('train',label,s,steps,cap,flush=True)
    trainset,val=resident() if not tiny else (DeviceData('train8',64,DEV,False),DeviceData('val8',64,DEV,False))
    torch.manual_seed(s)
    net=fresh(m,c).to(DEV)
    if m!=F:assert net.parameter_count()==199297
    opt=torch.optim.AdamW(net.parameters(),lr=c.lr,weight_decay=c.weight_decay)
    rng=np.random.default_rng(s+987123);step=0;best=(-1.,-float('inf'));elapsed=0.
    log=[];last=path/'last.pt'
    if last.exists():
        d=torch.load(last,map_location='cpu',weights_only=False)
        net.load_state_dict(d['model']);opt.load_state_dict(d['optimizer'])
        step=d['step'];rng.bit_generator.state=d['rng'];elapsed=d['elapsed'];log=d['curve'];best=d['best']
    if DEV=='cuda': torch.cuda.reset_peak_memory_stats()
    while step<steps and (cap is None or elapsed<cap):
        sync();start=time.perf_counter()
        i=step if cap is None else 30000*elapsed/cap
        factor=(i+1)/1500 if i<1500 else .5*(1+math.cos(math.pi*(i-1500)/28500))
        opt.param_groups[0]['lr']=lr*factor
        batch=trainset.batch(rng.integers(0,trainset.count,size=c.batch_size))
        net.train();opt.zero_grad(set_to_none=True)
        loss=loss_for(net(batch),batch,c,POS)
        if not torch.isfinite(loss):raise FloatingPointError(label)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),c.clip,error_if_nonfinite=True)
        opt.step();sync();step+=1;elapsed+=time.perf_counter()-start
        if step==1 or step%c.eval_every==0 or step==steps or (cap is not None and elapsed>=cap):
            solved,bce=validation(net,val,c,POS)
            rank=(solved,-bce);improved=rank>best
            if improved:best=rank
            log.append(dict(step=step,val=solved,bce=bce,training_seconds=elapsed,lr=lr*factor))
            state=dict(model=net.state_dict(),config=c.dict(),step=step,best=best)
            if improved:atomic_checkpoint(path/'best.pt',state)
            atomic_checkpoint(last,dict(state,optimizer=opt.state_dict(),rng=rng.bit_generator.state,curve=log,elapsed=elapsed))
            put(path/'curve.json',log)
    rec=dict(model=m,label=label,seed=s,lr=lr,steps=step,training_seconds=elapsed,best_val=best[0],best_bce=-best[1],
        params=net.parameter_count(),budget_seconds=cap,sha=sha(path/'best.pt'),peak_bytes=torch.cuda.max_memory_allocated() if DEV=='cuda' else 0)
    put(path/'result.json',rec)
    return path/'best.pt'
def short():
    rows=budget()
    if np.mean([r['delta_pp'] for r in rows])<=0:return
    # Active time on this accelerator, independent of validation/copying time.
    c=read(OUT/'time'/'8_64_64_F4-graph_raw_train.json')
    cap=c['median_ms']*30
    put(OUT/'time_cap.json',dict(seconds=cap,basis='30000 x median A100 raw F4 step, 8x8, batch 64'))
    tag='R64-short'
    run_group('short',[(tag,R,{s:train(R,s,.001,tag,cap=cap) for s in S})])
def pilots():
    choices={};scores=[]
    def pilot(m,lr):
        w=train(m,101,lr,f'pilot_{m}_{lr}',3000)
        z=read(w.parent/'result.json');scores.append(z)
        table(OUT/'lr.csv',scores)
        return z['best_val'],-z['best_bce'],-lr
    for m in (X,Y):
        choices[m]=max((.0003,.001),key=lambda lr:pilot(m,lr))
    if .0003 in choices.values():
        for lr in (.0003,.001):pilot(R,lr)
    put(OUT/'lr_frozen.json',choices)
    return choices
def B():
    lr=pilots()
    records=[]
    for m in (X,Y):
        records.append((m,m,{s:train(m,s,lr[m],m) for s in S}))
    run_group('B',records)
def E():
    lr={R:.001,F:.0003,Y:read(OUT/'lr_frozen.json')[Y]}
    records=[(m,m,{s:train(m,s,lr[m],m) for s in EX}) for m in (R,Y,F)]
    run_group('E',records)

@dataclass(frozen=True)
class ERLoop(ec.Config):
    def validate(self):
        if not (self.model=='Loop4x4' and self.share_weights and self.outer_steps==4 and self.hops==4
                and self.filter=='binomial' and self.architecture=='recurrent'):raise ValueError(self)
        # Compare all remaining fields to the frozen November F4 protocol.
        check=ec.Config(**dict(self.dict(),model='F4-bin',share_weights=False,architecture='feedforward'))
        check.validate()
        return self
def er_config(s,smoke=False):
    c=ec.make('er','F4-bin',s,'smoke' if smoke else 'final',lr=.0003,device=DEV,threads=2)
    return ERLoop(**dict(c.dict(),model='Loop4x4',share_weights=True,architecture='recurrent')).validate()
def allocation():
    if DEV=='cuda':
        import fcntl
        os.fstat(8);os.fstat(9)
        fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
def er_init():
    os.environ['REACH_DATA']=str(A/'graphs')
    os.environ['REACH_ROOT']=str(OUT/'er')
    ertrain.allocation=allocation
def er_model(m,s):
    if m=='Loop4x4':
        c=er_config(s);p=c.directory()/'checkpoint_best.pt'
    else:p=A/f'{m}_{s}.pt'
    x=torch.load(p,map_location='cpu',weights_only=False)
    if m!='Loop4x4':c=ec.Config(**x['config']).validate()
    assert c.seed==s and c.model==m and c.family=='er'
    assert x['data_hash']==read(A/'graphs/manifest.json')['data_hash']
    model=em.Encoder(c);model.load_state_dict(x['model'])
    return model.to(DEV),sha(p)
def D():
    er_init()
    for s in S:
        print('ER train',s,flush=True)
        res=ertrain.train(er_config(s));assert res['status']=='completed'
    rows=[]
    for n in (32,64,128):
        ds=Dataset('er','test_far',n);assert len(ds)==16000
        for m in ('R16-one','F4-bin','Loop4x4'):
            for s in S:
                net,h=er_model(m,s)
                for k in (1,2,4,8):
                    t,r=(16*k,1) if m=='R16-one' else (4,4*k)
                    p=OUT/'er'/f'{m}_{s}_{n}_{k}.json'
                    if not p.exists():
                        net.outer_steps=t
                        if m!='R16-one':
                            for b in net.blocks:
                                b.fixed_coeff=em.coefficients('binomial',r).to(b.fixed_coeff);b.hops=r
                        metric,*_=ertrain.predict(net,ds,torch.device(DEV),64,save_path=p.with_suffix('.npz'))
                        put(p,dict(model=m,seed=s,n=n,factor=k,T=t,r=r,weight_sha=h,params=net.operations()['parameters'],
                            balanced_accuracy=100*metric['balanced_accuracy'],accuracy=100*metric['accuracy'],f1=100*metric['f1'],
                            mask_sha=sha(p.with_suffix('.npz'))))
                    z=read(p);assert z['weight_sha']==h
                    rows.append(z)
                table(OUT/'er_per_seed.csv',rows)
        print('ER eval',n,flush=True)
