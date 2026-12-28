"""One immutable unit. Each invocation gets its own Python interpreter."""
import os,sys,time,json
from pathlib import Path
from plan28 import V,OUT,P,LV,ROOT,D,S,STAGES,read,MODELS,LOOP,EX,EXTRA
def seedcheck(vt,a,n):
    for s in S:
        z=read(V/f'{a}_{s}_{n}/done.json')
        assert z and z['seed']==s and z['arm']==a and z['steps']==n
        if n==500:
            ref=read(V/f'ctrl_{s}_500/done.json')
            assert z['init']==ref['init'] and z['stream']==ref['stream']
def d12(vt,a,n,i=0):
    for s in S:vt.evaluate(a,s,n,[12],i)
    r=vt.choose(a,n)
    assert r in vt.POWERS[1:]
def score(vt,a,s,n,i=0):
    select=read(vt.V/f'{a}_{n}_r.json')
    assert select and select['r'] in vt.POWERS[1:]
    vt.evaluate(a,s,n,vt.DEPTHS,i)
    assert select==read(vt.V/f'{a}_{n}_r.json')
    for d in [12,*vt.DEPTHS]:
        for sh in (0,1):
            for r in vt.POWERS:
                z=read(vt.V/f'{a}_{s}_{n}/v{d}_{sh}_{r}.json')['result']
                assert (z['depth'],z['order'],z['r'])==(d,('direct','shuffle')[sh],r)
                assert 0<=z['accuracy']<=1
def support(t):
    import vt27 as vt
    k,a,n=t[1:4];n=int(n)
    if k=='fit':
        assert n==2000
        s=int(t[4])
        assert (V/f'{a}_{s}_500/resume.pt').exists()
        vt.training(a,s,n)
        assert read(V/f'{a}_{s}_{n}/done.json')['steps']==n
    else:
        seedcheck(vt,a,n)
        if k=='choose':d12(vt,a,n)
        elif k=='eval':score(vt,a,int(t[4]),n)
        else:raise ValueError(t)
def link(src,dst):
    assert src.exists()
    try:dst.symlink_to(os.path.relpath(src,dst.parent),target_is_directory=src.is_dir())
    except FileExistsError:assert dst.resolve()==src.resolve()
def phrases(t):
    import vt27 as vt
    P.mkdir(exist_ok=True)
    vt.V=P
    i=int(t[1]);phase=t[2];zero=f'zero{i}';tune=f'p{i}'
    if phase=='zero':
        for s in S:
            dest=P/f'{zero}_{s}_0'
            dest.mkdir(exist_ok=True)
            link(V/f'1a_{s}_500/adapter.pt',dest/'adapter.pt')
        d12(vt,zero,0,i)
    elif phase=='before':
        score(vt,zero,int(t[3]),0,i)
    elif phase=='tune':
        s=int(t[3])
        vt.training(tune,s,100,i,V/f'1a_{s}_500')
        meta=read(P/f'{tune}_{s}_100/done.json')
        assert meta['steps']==100 and meta['phrase']==i and meta['seed']==s
        vt.evaluate(tune,s,100,[12],i)
    elif phase=='pick':
        assert all(read(P/f'{tune}_{s}_100/done.json')['steps']==100 for s in S)
        vt.choose(tune,100)
    elif phase=='after':
        score(vt,tune,int(t[3]),100,i)
    else:raise ValueError(t)
def publish():
    import vt27 as vt
    # Keep incomplete phrase runs away from vt27.report, which expects a full grid.
    for i in range(1,len(vt.PHRASES)):
        for a,n in [(f'zero{i}',0),(f'p{i}',100)]:
            for s in S:
                d=P/f'{a}_{s}_{n}'
                assert len(list(d.glob('v*.json')))==120
                link(d,V/d.name)
            f=P/f'{a}_{n}_r.json'
            link(f,V/f.name)
    vt.report('11_phrases')
    assert (V/'validation.csv').stat().st_size>0
def loop(job,t):
    from loop27 import train as tr
    from loop27.base import OUT as lout,read as lr
    assert (Path.cwd() / lout).resolve()==(LV/'results/loop27').resolve()
    assert tuple(tr.S)==LOOP and tuple(tr.EX)==EX and (tr.X,tr.Y)==MODELS and (tr.R,tr.Y,tr.F)==EXTRA
    if job=='06.pilots':
        result=tr.pilots()
        assert set(result)==set(MODELS)
    elif job.startswith(('06.fit.','12.fit.')):
        m,s=t[2],int(t[3])
        rates=lr(lout/'lr_frozen.json')
        if t[0]=='12':rates.update({tr.R:.001,tr.F:.0003})
        path=tr.train(m,s,rates[m],m)
        rec=lr(path.parent/'result.json')
        assert rec['steps']==30000 and rec['seed']==s
    elif job=='06_tied':
        for m in MODELS:
            for s in LOOP:assert lr(lout/'train'/m/str(s)/'result.json')['steps']==30000
    elif job=='10_extrapolate':
        import maze27
        assert os.environ['LANE']=='main'
        for fd in (8,9):os.fstat(fd)
        maze27.main(job)
        assert (lout/'er_per_seed.csv').exists()
    elif job=='12.short':
        tr.short()
    elif job=='12_repeats':
        from loop27.report import report
        tr.E()
        report('E')
        assert (lout/'selection_E.json').exists()
    else:raise ValueError(job)
def work(job):
    t=job.split('.')
    if job.startswith('04.'):return support(t)
    if job.startswith(('06','10','12.','12_')):return loop(job,t)
    if job=='07_gate':
        import vt27 as vt
        vt.experiment3()
        assert (V/'ppl.csv').exists()
        vt.report(job)
    elif job.startswith(('08','09')):
        import text27 as txt
        assert txt.RUN.resolve()==(OUT/'legacy').resolve()
        txt.RUN.mkdir(parents=True,exist_ok=True)
        if job=='08_legacy':
            txt.previous()
        elif job=='09_neighbors':
            txt.neighbors()
            assert (OUT/'REPORT_MAZE_TEXT_RU.md').is_file()
        else:
            d=txt.one(t[2],int(t[3]))
            assert read(d/'done.json')['steps']==12000
    elif job.startswith('11.'):phrases(t)
    elif job=='11_phrases':publish()
    elif job=='12a_ov':
        import ov27
        ov27.run()
        assert (OUT/'REPORT_BOV_SMALL_RU.md').is_file() and (OUT/'ov/gates.json').exists()
    else:raise ValueError(job)
if __name__=="__main__":
    print(time.ctime(),os.environ['LANE'],sys.argv[1],flush=True)
    work(sys.argv[1])
    print(time.ctime(),'finished',sys.argv[1],flush=True)
