"""Dry run only. Build the report from in-memory fixtures, isolated in a temporary directory."""
from .base import *
import tempfile
from . import report as rep
def dry_run():
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        rep.OUT=tmp
        rep.table=lambda *a: None
        rep.budget=lambda:[dict(F4_val=0,R64_val=0)]
        rep.training_rows=lambda:[]
        rep.timings=lambda rows: ({},[])
        cases=[]
        for m in [F,R,M,X,Y,'R64-short']:
            role=m if m!='R64-short' else R
            for s in (S+EX if m in (F,R,Y) else S):
                for size in (8,12,16):
                    for params in grid(role,size):
                        ds=('validation' if size==8 else 'confirm')+str(size)
                        cases.append(dict(model=m,seed=s,size=size,dataset=ds,setting=rep.key(*params),solved=0,f1=0,params=0))
        rep.export=lambda: cases
        for stage,models in [('A',[F,R,M]),('C',[]),('short',['R64-short']),('B',[X,Y]),('D',[]),('E',[])]:
            if models:put(tmp/f'selection_{stage}.json',{f'{m}/{s}':dict(choice=rep.fixed(m,8)) for m in models for s in (8,12,16)})
            if stage=='D':
                table(tmp/'er_per_seed.csv',[dict(model=m,seed=s,n=n,factor=k,balanced_accuracy=0)
                    for m in ('F4-bin','R16-one','Loop4x4') for s in S for n in (32,64,128) for k in (1,2,4,8)])
            rep.report(stage)
            print('rendered',stage)
        assert (tmp/'REPORT_A_RU.md').exists()
    assert rep.paired(dict.fromkeys(S,-5),dict.fromkeys(S,0),'test',8,'f1')['decision']=='не установлено'
if __name__=='__main__':dry_run()
