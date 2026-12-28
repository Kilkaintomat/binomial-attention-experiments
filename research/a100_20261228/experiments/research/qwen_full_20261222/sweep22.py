from large18 import *
def main(cfg,dest):
    data=VT();m=transfer.load();paramspec(cfg,11)
    params=adapters(m,'2b')
    restore(params,Path(cfg['parent'])/'adapter.pt')
    C.heads={int(k):v for k,v in cfg['heads'].items()};C.active=False;C.r=4
    rows=[];d12=[]
    for a in [0.,.1,.25,.5,1.]:
        C.alpha=a
        scores,heads=evaluate(m,data,dest,f'a{a}',bs=cfg['bs'])
        if a==0.:
            for depth in DS:
                old=np.load(Path(cfg['parent'])/'after'/f'd{depth}.npz')
                new=np.load(dest/f'a{a}'/f'd{depth}.npz')
                assert np.array_equal(new['logits'],old['logits']),'alpha=0 identity failed'
        for d,value in scores.items():rows.append(dict(alpha=a,r=4,depth=d,accuracy=value))
        d12.append((scores[12],a))
        table(dest/'alpha_grid.csv',rows)
        print('alpha',a,scores,flush=True)
    pick=lambda z:max(z,key=lambda item:item[0])[1]
    put(dest/'done.json',dict(best=pick(d12),best_positive=pick(d12[1:]),candidates=cfg['heads'],identity=True,selection_depth=12))
if __name__=='__main__':main(state(),output())
