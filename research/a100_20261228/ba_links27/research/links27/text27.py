"""Textual Maze. Labels are accessed only after the forward pass."""
from mazeR import (RUN,SEEDS,summary,rows,legacy,build,prepare,shuffle_graph,save,read,put,table,
                   digest,summarize,done,pulse)
from soft22 import poly,merge
import os,sys,math,torch,numpy as np
from pathlib import Path
from torch.nn import functional as F
ROOT=Path(os.environ['LINKS'])/'results'
def previous():
    combined=[]
    for mask in ('masked','free'):
        for method in ('V0','B-lin'):
            for s in SEEDS:
                d=RUN/f'{mask}_{method}_{s}';d.mkdir(parents=True,exist_ok=True)
                c=dict(mask=mask,method=method,seed=s,kind='legacy')
                if not read(d/'done.json'):legacy(d,c)
                combined.extend(dict(**c,**v) for v in rows(d/'metrics.csv'))
    table(RUN/'legacy.csv',combined)
    md=['# Текстовый Maze, повторная оценка 4.1','','Маска | метод | разбиение | группа | EM % | F1 %','---|---|---|---|---:|---:']
    for k in sorted({(x['mask'],x['method'],x['condition'],x['group']) for x in combined}):
        a=[x for x in combined if (x['mask'],x['method'],x['condition'],x['group'])==k]
        md.append(' | '.join(k)+''.join(f' | {100*np.mean([float(x[m])for x in a]):.2f}' for m in ['exact','f1']))
    (ROOT/'REPORT_4_1_RU.md').write_text('\n'.join(md))
def forward(m,x,r):
    n=(x.size(1)-5)//9;assert 9*n+5==x.size(1)
    pos=m.pos.weight[:581]
    if x.size(1)!=581:pos=F.interpolate(pos.T[None],size=x.size(1),mode='linear',align_corners=True)[0].T
    z=m.emb(x)+pos;att=[]
    for i,b in enumerate(m.blocks):
        if i<2:
            z=b(z,dict(mask=None,r=1,causal=False,observe=None),i)
            continue
        t=b.ln(z);q=b.project(b.q,t,8);k=b.project(b.k,t,4).repeat_interleave(2,dim=1);v=b.values(t)
        a=((q@k.transpose(-1,-2))/math.sqrt(b.h)).float().softmax(-1).to(q.dtype)
        att.append(a[:,:,-n:,-n:].float())
        f=a@v if r==1 else poly(lambda u:a@u,v,r)
        z=z+b.o(merge(f));z=z+b.ff(b.ln2(z))
    return m.head(m.norm(z[:,-n:])).float(),torch.stack(att,1)
def objective(m,x,y,target,r,labels):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        logits,att=forward(m,x,r)
    mass=(att*target[:,None,None]).sum(-1)
    ce=F.cross_entropy(logits.transpose(1,2),y,weight=logits.new_tensor([1.,2.624768496230807]))
    loss=ce-mass.clamp_min(1.e-30).log().mean() if labels else ce
    return loss,logits.argmax(-1),mass.mean((1,2,3))
@torch.no_grad()
def evaluate(m,d,split,r,device,cap):
    m.eval();pr=[];yy=[];mass=[];h='0'*64
    for j in range(0,cap,8):
        b=prepare(split,np.arange(j,min(j+8,cap)),'mix',False,'free',1400000+j,device)
        loss,p,w=objective(m,b['x'],b['y'],b['a'],r,False)
        assert torch.isfinite(loss) and torch.isfinite(w).all()
        pr.append(p.cpu().numpy());yy.append(b['y'].cpu().numpy());mass.append(w.cpu().numpy())
        h=digest(bytes.fromhex(h),b['x'].cpu().numpy(),yy[-1])
    p,y,a=map(np.concatenate,(pr,yy,mass));length=y.sum(1)-1
    np.savez_compressed(d/f'{split}_r{r}.npz',pred=p.astype('uint8'),gold=y.astype('uint8'),mass=a)
    return [dict(split=split,group=k,r=r,hash=h,mass=float(a[idx].mean()),**summarize(p,y,idx))
            for k,idx in [('all',length>=0),('short',length<=8),('long',length>8)] if idx.any()]
def one(arm,s,device='cuda',steps=12000):
    d=RUN/f'{arm}_{s}';d.mkdir(parents=True,exist_ok=True)
    if read(d/'done.json'):return d
    r=1 if arm in ('5a','5c') else 16
    torch.manual_seed(s);m=build('free','B-lin' if r>1 else 'V0',device)
    init=digest(*(p.detach().cpu().numpy()for p in m.parameters()))
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    ck=d/'resume.pt';trace=[];start=0;h='0'*64
    if ck.exists():
        a=torch.load(ck,map_location=device,weights_only=False)
        m.load_state_dict(a['net']);opt.load_state_dict(a['opt']);start,h,trace=a['state']
    bs=32 if device=='cuda' else 2
    ids=np.random.default_rng(s+987123).integers(0,10000,(steps,bs))
    for i in range(start,steps):
        b=prepare('train',ids[i],'mix',False,'free',500000*s+i,device)
        x,y,a=b['x'],b['y'],b['a']
        assert a.diagonal(dim1=-2,dim2=-1).all()
        h=digest(bytes.fromhex(h),ids[i],x.cpu().numpy())
        if arm=='5e':
            sh=shuffle_graph(a.cpu().numpy(),np.random.default_rng(900000*s+i))
            t=torch.as_tensor(sh,device=device)
            assert torch.equal(t.sum(-1),a.sum(-1)) and not torch.equal(t,a)
            a=t
        f=i/steps
        opt.param_groups[0]['lr']=.0003*(min(1.,(f+1/12000)/.05) if f<.05 else .5*(1+math.cos(math.pi*(f-.05)/.95)))
        m.train();opt.zero_grad(set_to_none=True)
        loss,p,w=objective(m,x,y,a,r,arm in ('5c','5d','5e'))
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%200==0 or i+1==steps:
            t=dict(step=i+1,loss=loss.item(),train_mass=w.mean().item());trace.append(t)
            pulse(d,**t);table(d/'trace.csv',trace)
        if (i+1)%500==0 or i+1==steps:save(ck,dict(net=m.state_dict(),opt=opt.state_dict(),state=(i+1,h,trace)))
    save(d/'model.pt',m.state_dict())
    cap=1000 if device=='cuda' else 2
    vals=evaluate(m,d,'dev8',r,device,cap)
    for rr in ([16,32] if r>1 else [1]):vals+=evaluate(m,d,'val12',rr,device,cap)
    table(d/'metrics.csv',vals);done(d,arm=arm,seed=s,init=init,stream=h,steps=steps)
    return d
def neighbors():
    obs=[]
    for seed in SEEDS:
        match=set()
        for arm in ('5a','5b','5c','5d','5e'):
            d=one(arm,seed);z=read(d/'done.json')
            match.add((z['init'],z['stream']));assert len(match)==1
            obs.extend(dict(arm=arm,seed=seed,**v) for v in rows(d/'metrics.csv'))
    table(RUN/'neighbors.csv',obs)
    def cell(arm,split,group,r):
        return sorted([x for x in obs if (x['arm'],x['split'],x['group'],x['r'])==(arm,split,group,r)],key=lambda x:x['seed'])
    keys=sorted({(x['arm'],x['split'],x['group'],x['r']) for x in obs})
    md=[];brief=[]
    for k in keys:
        a=cell(*k);assert len(a)==3
        arm,split,group,r=k
        x,y,m=[np.mean([100*float(v[key])for v in a]) for key in ('exact','f1','mass')]
        if group=='all' and split=='dev8':brief.append(f'{arm} {x:.2f}%')
        ref=cell('5c' if arm=='5d' else '5a',split,group,'1')
        assert [v['hash']for v in a]==[v['hash']for v in ref]
        ci=summary([100*(float(t['exact'])-float(u['exact']))for t,u in zip(a,ref)])
        md.append(' | '.join(k)+f" | {x:.2f} | {y:.2f} | {m:.2f} | {ci['mean']:+.2f} [{ci['low']:+.2f}, {ci['high']:+.2f}]")
    vals={k:np.mean([float(x['exact'])for x in obs if x['group']=='all' and x['split']=='dev8' and x['arm']==k])for k in ('5b','5d','5e')}
    if vals['5e']>=.05:
        interpretation='Случайный контроль достиг 5% или более. Специфический вклад истинного графа требует отдельного сравнения.'
    elif vals['5d']>=.5 and vals['5b']<.05:
        interpretation='Результат согласуется с трудностью поиска соседства в тексте.'
    else:
        interpretation='Совместный прогноз для 5b, 5d и 5e не подтвердился.'
    (ROOT/'REPORT_MAZE_TEXT_RU.md').write_text('\n'.join(['# Maze со случайными именами','','Точный путь на 8×8. '+', '.join(brief)+'. '+interpretation,'',
        'Сравнение с 5a, для 5d с 5c. Парные 95% интервалы по трём seed. Фиксированный последний шаг 12 000. Разметка со средним весом 1 по двум блокам, головам и клеткам. Для 5e контроль сохраняет степени каждой вершины. Масса на валидации всегда считается на истинном соседстве.','',
        'Ветка | размер | пути | r | EM % | F1 % | масса % | Δ EM п. п. и ДИ','---|---|---|---:|---:|---:|---:|---',*md]))
if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    {'08_legacy':previous,'09_neighbors':neighbors}[sys.argv[1]]()
