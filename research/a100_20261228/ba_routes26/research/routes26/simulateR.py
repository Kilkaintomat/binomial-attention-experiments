"""Run a deterministic rehearsal in a temporary directory, with no CUDA or live writes."""
import tempfile
from pathlib import Path
import runR,baseR,summaryR
from baseR import read,put,table,SEEDS,GRID,DEPTHS
def rehearse():
    with tempfile.TemporaryDirectory()as tmp:
        home=Path(tmp);run=home/'results';run.mkdir()
        (home/'DEVIATIONS.md').write_text('dry run')
        for ns in [baseR,runR,summaryR]:ns.RUN=run;ns.HOME=home
        runR.PREVIOUS=home/'previous'
        assert not runR.previous_ready()
        put(runR.PREVIOUS/'STATUS.json',dict(status='running',active='3_d1_fixed_q4_33'))
        assert not runR.previous_ready()
        put(runR.PREVIOUS/'STATUS.json',dict(status='finished',active=None))
        assert runR.previous_ready()
        jobs=[]
        def fake(key,script,estimate,**spec):
            assert (Path(__file__).parent/script).is_file()
            jobs.append(key);folder=baseR.path(key);folder.mkdir();put(folder/'spec.json',spec)
            z=dict(steps=spec.get('steps',0),median_s=.1,seconds=1.)
            data=[];hs=[];k=spec['kind'];seed=spec.get('seed',11)
            if script=='bigR.py':
                if k=='fit':
                    z.update(init='X',stream='Y',alpha=.05,hit=.6,before=30.)
                else:
                    if k=='map':
                        hs=[dict(layer=i*4+3,head=h,hit=.21,mass=.1,sink=.05,entropy=1.,split='train',edge=edge,depth=dep,order='direct')
                            for i in range(6)for h in range(8)for dep in range(1,9)for edge in ('R_q','R_c','L_q','L_c')]
                    if k=='e_eval':z.update(before=30.,ppl=30.2)
                    modes=['plain','selected','raw','right','wrong','left','top1','mix','kron','open']
                    for m in modes:
                        for dep in (DEPTHS if k=='e_eval' else [12,16,32]):
                            for o in ['direct','shuffle']:
                                for r in ([16,32,64,96,128] if m in ('raw','right','wrong','top1','left') and k!='k_eval' else [96]):
                                    data.append(dict(mode=m,operator=m,r=r,subset='pair',alpha=1.,depth=dep,order=o,split='valid',acc=.5,all4=.1))
            elif script=='smallR.py':
                z.update(minimum=.8)
                if k=='masked':
                    data=[dict(depth=dep,r=16,loops=4,acc=.6,order=o)for dep in (12,16,32)for o in ('direct','shuffle')]
            elif script=='mazeR.py':
                z.update(loops=3,relative_time=.92,relative_flops=.98,le4=.7)
                if k=='train':data=[dict(r=r,split=split,group=g,exact=.4,f1=.5) for split in ('dev8','val12','val16')for g in ('all','short','long')for r in (1,16,32,64)]
            if data:table(folder/'metrics.csv',data)
            if hs:table(folder/'heads.csv',hs)
            put(folder/'done.json',z)
            return z
        runR.job=fake;runR.log=lambda *args:None
        runR.campaign()
        assert '2_fit_E2-fix_33'in jobs and '4_debug'in jobs and '3_audit'in jobs
        assert jobs.index('5_cpu')<jobs.index('5_fit_1_11')
        assert len(set(jobs))==len(jobs) and not (home/'errors.log').exists()
        assert not (home/'analysis_errors.log').exists()
        assert (run/'paired.csv').is_file() and list(home.glob('REPORT*md'))
        print('dry run OK',len(jobs),'jobs',len(baseR.rows(run/'paired.csv')),'paired comparisons')
if __name__=='__main__':rehearse()
