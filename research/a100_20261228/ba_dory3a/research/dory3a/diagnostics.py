from collections import defaultdict
import csv, json, statistics as st
from pathlib import Path
import numpy as np
import torch
from model import Point

def write(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(file)

def diagnostic(net,out,ping):
    vt=json.loads(Path('data/vt.json').read_text())['sets']
    data={'FineWeb':np.load('data/diag.npz')['ids'],
          'VT4':np.array([x for x,l in vt['probe4']]),'VT8':np.array([x for x,l in vt['probe8']])}
    attn=defaultdict(list)
    states=defaultdict(list)
    for name,xs in data.items():
        slices={'first':slice(0,1),'ordinary':slice(1,None if name=='FineWeb' else -1)}
        if name!='FineWeb':slices['answer']=slice(-1,None)
        for start in range(0,len(xs),4):
            ping('3a.0',name,start)
            batch=torch.as_tensor(xs[start:start+4],device=net.device,dtype=torch.long)
            B,T=batch.shape
            prev={}
            def probe(t,x,y,a,lin,parts):
                if t:
                    for layer,mat in a.items():
                        old=prev[layer].float()
                        now=mat.float()
                        delta=now-old
                        fields=torch.stack((.5*delta.abs().sum(-1),
                              (old.argmax(-1)==now.argmax(-1)).float(),
                              delta.norm(dim=-1)/old.norm(dim=-1).clamp_min(1e-12)),dim=-1)
                        for tag,sl in slices.items():
                            attn[name,tag,layer,t].append(fields[:,:,sl,:].mean((0,2)).cpu().numpy())
                prev.update(a)
                d=y.float()-x.float()
                length=d.norm(dim=-1).clamp_min(1e-12)
                parts['other']=d-sum(parts.values())
                cols=dict(relative_state=length/x.float().norm(dim=-1).clamp_min(1e-12),
                          relative_error=(d-lin).norm(dim=-1)/length,
                          cosine=torch.nn.functional.cosine_similarity(d,lin))
                for label,v in [('linear',lin),*parts.items()]:
                    cols[label+'_relative_norm']=v.norm(dim=-1)/length
                    cols[label+'_projection']=(v*d).sum(-1)/length.square()
                values=torch.stack(list(cols.values()),-1).view(B,T,-1)
                for tag,sl in slices.items():
                    states[name,tag,t+1].append(dict(zip(cols,values[:,sl].mean((0,1)).tolist())))
            net.forward(batch,Point('FULL',4),probe)
    rows=[]
    for (name,tag,layer,t),v in attn.items():
        for h,(tv,hit,rel) in enumerate(np.mean(v,0,dtype=np.float64)):
            rows.append(dict(dataset=name,row=tag,layer=layer,head=h,t=t,next=t+1,tv=tv,hit=hit,relative_l2=rel))
    write(out/'attention.csv',rows)
    summary=[]
    for (name,tag,t),data0 in states.items():
        summary.append(dict(dataset=name,row=tag,t=t,
                            **{k:st.mean(x[k] for x in data0) for k in data0[0]}))
    write(out/'states.csv',summary)
    def mean(records,key):
        groups=defaultdict(list)
        for row in records:
            if row['row']=='ordinary':groups[row['dataset']].append(row[key])
        return sum(st.mean(groups[k])*w for k,w in (('FineWeb',.5),('VT4',.25),('VT8',.25)))
    moving=sum(mean([x for x in rows if x['layer']==i and x['head']==h and x['t']==2],'tv')>.1
               for i in net.att_layers for h in range(24))
    projection=mean([x for x in summary if x['t']==3],'linear_projection')
    metrics={f'{name}{t}':mean([x for x in rows if x['t']==t],name) for t in (1,2,3) for name in ('tv','hit')}
    assert np.isfinite(list(metrics.values())+[projection]).all()
    result=dict(moving=int(moving),projection=float(projection),short=bool(moving>36 and projection<.1),**metrics)
    (out/'gate.json').write_text(json.dumps(result,indent=2))
    print('3a.0',result,flush=True)
    return result['short']
