"""Simulates only policy decisions, in throwaway paths completely outside training results."""
import tempfile,os,sys,collections
from pathlib import Path
src=Path(__file__).parent.resolve()
sys.path.insert(0,str(src))
with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    import sequence18 as q
    (q.J/'check2.exit').write_text('0')
    q.put(q.directory(0)/'repeat/done.json',{'noise':.02})
    q.run=lambda c:0
    q.status=lambda *a:None
    q.event=lambda *a:None
    for scenario in ('fail','normal','success','late','alt'):
        seen={}
        q.PENDING.clear();q.DIAGNOSTICS.clear()
        def dummy(specs,width=1):
            values=[]
            for j in specs:
                key=(j['step'],j['name'])
                if key in seen:assert seen[key]==j,key
                seen[key]=j
                b=j.get('method')=='B-lin' or j['kind']=='A2'
                score=.95 if b else .91
                passed=scenario not in ('fail','late') or (scenario=='late' and int(j.get('level',0))>=3)
                if scenario=='normal':score=.91
                selected={} if (scenario=='alt' and j.get('size')=='2b') else {'3':[1]}
                q.put(q.path(j)/'speed.json',dict(projected=3000))
                values.append(dict(capacity=4,seconds_step=.1,passed=passed,val_id=.96 if passed else .25,by_depth={'1':score,'12':score},val_ood=score,sbar=.6,s16=.01,s32=.001,bounds=[1000,2500],d16=score,d32=score,candidates=selected,stream='ok',init='same',best=.25))
            return values
        q.batch=dummy
        q.main()
        jobs=list(seen.values())
        if scenario=='fail':
            assert not any(j.get('method','V0')!='V0' and j['kind']!='pack' for j in jobs)
        if scenario in ('fail','normal','late'):
            assert not any(j['kind'] in ('sweep','A1','A2') for j in jobs)
        if scenario=='success':
            assert any(j.get('size')=='4b' for j in jobs)
        print(scenario,len(seen),collections.Counter(k[0] for k in seen))
