"""Stage 12a. The deadline covers all work, including a restart."""
import os,time,sys,math,json,statistics as st,csv,subprocess,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from kin27 import batch,oracle_A,checks,audit,oracle
ROOT=Path(os.environ.get('LINKS','.'))/'results'/'ov'
METHODS=('V0','L','B-lin','own','unit','1n','MLP')
DESCR={'V0':'V0','L':'L','B-lin':'B-lin','own':'B-ov-own (Σ норм)','unit':'B-ov-own (κ=1)','1n':'B-ov-1n','MLP':'B-ov+MLP','O2':'O2','O3':'O3','O4':'O4'}
SEEDS=(11,22,33)
def put(f,x):
    tmp=f.with_suffix('.pending')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2));tmp.replace(f)
def read(f):return json.loads(f.read_text()) if f.exists() else None
def gen(seed,d,b,task,mode,dev):
    return batch(seed,d,b,task,dev,gold=mode=='O2')
def projectors(v,o):
    # v and o are PyTorch Linear weights. V_h (d x 32), O_h^T (d x 32).
    v=v.reshape(8,32,256).transpose(1,2).float()
    o=o.T.reshape(8,32,256).transpose(1,2).float()
    # Thin QR preserves all nonzero singular values. Differentiate through kappa.
    with torch.autocast(v.device.type,enabled=False):
        rv=torch.linalg.qr(v)[1];ro=torch.linalg.qr(o)[1]
        return torch.linalg.matrix_norm(rv@ro.transpose(1,2),ord=2).sum().clamp_min(1.e-12)
def split(z):return z.reshape(*z.shape[:2],8,32).transpose(1,2)
def join(z):return z.transpose(1,2).flatten(2)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(256);self.post=nn.LayerNorm(256)
        self.q,self.k,self.v,self.o=[nn.Linear(256,256,bias=False)for _ in range(4)]
        self.ff=nn.Sequential(nn.Linear(256,1024),nn.GELU(),nn.Linear(1024,256))
    def att(self,t,valid):
        logits=split(self.q(t))@split(self.k(t)).transpose(2,3)/math.sqrt(32)
        return logits.masked_fill(~valid[:,None,None],-torch.inf).float().softmax(-1).to(logits.dtype)
    def forward(self,x,valid,mode,r,truth=None,manual=None):
        t=self.norm(x)
        if truth is not None:a=truth.to(t.dtype)
        else:a=self.att(t,valid)
        def move(z):return self.o(join(a@split(self.v(z))))
        if manual is not None:
            # Read out the terminal coordinate of a hand-coded automaton. Other coordinates
            # never contribute to it. Normalize by its binomial coefficient in log space.
            w,origin=manual
            n=len(x);D=w.shape[1];idx=torch.arange(n,device=w.device)
            edges=a[:,:6,:210:7,:210:7].float()
            state=F.one_hot(origin,30).float()
            with torch.autocast(x.device.type,enabled=False):
                for i in range(D):
                    state=(state[:,None]@edges[idx,w[:,i]]).squeeze(1)
                # The unique degree-D term is common up to a scalar across all candidates.
                return state.clamp_min(1.e-35).log()
        if mode=='B-lin':
            v=split(self.v(t));u=0.
            for j in range(r):
                step=a@v
                u=.5*(u+step);v=.5*(v+step)
            y=self.o(join(u/(1-2.**-r)))
        elif mode in ('own','unit','O2','O4','1n','MLP'):
            k=projectors(self.v.weight,self.o.weight) if mode in ('own','O2','O4') else 1.
            z=t
            for j in range(r):
                if mode in ('1n','MLP'):
                    z=z+move(self.norm(z))
                    if mode=='MLP':z=z+self.ff(self.post(z))
                else:z=.5*(z+move(z)/k)
            y=z-t
        else:y=move(t)
        x=x+y
        return x+self.ff(self.post(x))
class Small(nn.Module):
    def __init__(self,task):
        super().__init__();self.task=task
        self.emb=nn.Embedding(128,256,padding_idx=0)
        self.pos=nn.Embedding(230,256);self.blocks=nn.ModuleList(Block()for _ in range(4))
        self.norm=nn.LayerNorm(256)
        self.head=nn.Linear(256,{'KIN':1,'Z5':5,'S5':120}[task])
        nn.init.normal_(self.pos.weight,std=.02)
    def forward(self,b,mode,r):
        ids=b['x'];valid=ids!=0;pos=torch.arange(ids.size(1),device=ids.device)
        x=self.emb(ids)+self.pos(pos)
        mask=None
        if mode=='O2':
            mask=x.new_zeros((len(x),8,x.size(1),x.size(1)))
            mask[:,:6,:210:7,:210:7]=oracle_A(b).to(x.dtype)
        for i in range(2):x=self.blocks[i](x,valid,'V0',1)
        if mode=='O3':
            # Learn the two relation extractors. The same hand-written order rule reads each.
            y=[block(x,valid,'O3',r,manual=(b['word'],b['start']))for block in self.blocks[2:]]
            return torch.stack(y).mean(0).masked_fill(~valid[:,:210:7],-torch.inf)
        for _ in range(r if mode=='L' else 1):
            for i in [2,3]:x=self.blocks[i](x,valid,mode,r,mask)
        if self.task=='KIN':
            return self.head(self.norm(x[:,:210:7])).float().squeeze(-1).masked_fill(~valid[:,:210:7],-torch.inf)
        return self.head(self.norm(x[:,-1])).float()
def cost(n,r,variant,task):
    # Matmul FLOPs per token at inference, two per MAC. No nonlinearities, norm or scalar ops.
    d=256;att=4*d*d+2*n*d;ov=att;ff=16*d*d
    full=att+ov+ff
    if variant=='L':last=full*r
    elif variant=='B-lin':last=full+2*n*d*(r-1)
    elif variant=='O3':last=att+2*30*30*r/n
    elif variant=='V0':last=full
    else:last=(0 if variant=='O2' else att)+ov*r+ff*(1+r*(variant=='MLP'))
    return round(2*full+2*last+2*d*{'KIN':30,'Z5':5,'S5':120}[task]/n)
def guard():
    if time.time()>LIMIT-30:raise TimeoutError
def step_r(mode,d,f):return 1 if mode=='V0' else d*f
@torch.inference_mode()
def accuracy(m,mode,d,f,tag,dev,cap=256,timing=False):
    m.eval();ok=[];r=step_r(mode,d,f)
    for i in range(0,cap,16):
        guard()
        b=gen(tag+1000*d+i,d,16,m.task,mode,dev)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):
            z=m(b,mode,r)
        if not torch.isfinite(z.max(1).values).all():raise FloatingPointError
        ok.extend((z.argmax(1)==b['y']).cpu().tolist())
    pair=float(np.asarray(ok).reshape(-1,2).all(1).mean()) if m.task=='KIN' and d>1 else None
    ms=None
    if timing:
        times=[]
        for _ in range(12):
            if dev=='cuda':torch.cuda.synchronize()
            tic=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):m(b,mode,r)
            if dev=='cuda':torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-tic))
        ms=st.median(times[2:])
    return dict(d=d,r=r,acc=st.mean(ok),pair=pair,ms=ms,flops=cost(b['x'].size(1),r,mode,m.task))
def run_model(group,mode,task,s,steps,cap,depths,dev='cuda'):
    guard()
    key=f'{group}_{task}_{mode}_{s}'
    f=ROOT/(key+'.json')
    if f.exists():return read(f)
    print(key,flush=True)
    torch.manual_seed(s)
    m=Small(task).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
    trace=[];result=dict(group=group,task=task,mode=mode,seed=s,steps=steps,trace=trace,rows=[],instability=None)
    tune=5 if task=='KIN' else 24
    try:
        for i in range(steps):
            guard();m.train();opt.zero_grad(set_to_none=True)
            key0=s*100000+i
            rng=random.Random(key0);d=rng.randint(1,cap)
            # Same train-depth distribution and stream for every method. Sample the step multiple on train only.
            factor=rng.choice([1,2,4]) if group!='pilot' else 1
            r=step_r(mode,d,factor)
            b=gen(key0,d,32,task,mode,dev)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):
                z=m(b,mode,r)
            loss=F.cross_entropy(z,b['y'])
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not torch.isfinite(gn):raise FloatingPointError
            opt.param_groups[0]['lr']=3e-4*min((i+1)/100,1.)*.5*(1+math.cos(math.pi*i/steps))
            opt.step()
            if i==0 or (i+1)%100==0 or i+1==steps:
                row=dict(step=i+1,loss=loss.item(),train=float((z.argmax(1)==b['y']).float().mean()),lr=opt.param_groups[0]['lr'])
                if group=='pilot':row.update({f'D{k}':accuracy(m,mode,k,1,100000000,dev,128)['acc'] for k in (1,2)})
                trace.append(row);put(f.with_suffix('.progress'),result)
        torch.save(m.state_dict(),f.with_suffix('.pt'))
        # Select one multiplier per model on validation only. Freeze before the longer probes.
        grid=[1] if mode=='V0' or group=='pilot' else [1,2,4]
        val=[accuracy(m,mode,tune if group!='pilot' else 2,k,200000000,dev) for k in grid]
        metric='pair' if task=='KIN' else 'acc'
        chosen=max(range(len(grid)),key=lambda i:val[i][metric]);mult=grid[chosen]
        result.update(mult=mult,validation=val)
        put(f.with_suffix('.selected'),dict(mult=mult,val=val))
        for d in depths:
            for factor in grid:
                row=accuracy(m,mode,d,factor,200000000 if group=='ladder' else 300000000,dev,timing=True)
                row['primary']=factor==mult
                result['rows'].append(row)
    except FloatingPointError:
        result['instability']=dict(d=d,r=r,at=len(trace),step=i+1)
    put(f,result);return result

def average(z,metric):
    vals=[x[metric] for x in z['rows'] if x['primary'] and x[metric] is not None]
    return st.mean(vals) if vals and not z['instability'] else None
def fmt(v):return '—' if v is None else f'{100*v:.2f}'
def report(state):
    models=sorted([read(p) for p in ROOT.glob('*_*_*.json') if p.stem.split('_')[0] in ('pilot','main','ladder')],key=lambda x:(x['group'],x['task'],x['mode'],x['seed']))
    pred=['не проверено']*4
    stats=[];data=[];rows=[];results={};fail=[]
    for z in models:
        task=z['task'];mode=z['mode'];seed=z['seed']
        if z['instability']:fail.append(f"{mode}/{task}/{seed} {z['instability']}")
        for t in z['rows']:
            data.append(dict(group=z['group'],task=task,mode=mode,seed=seed,**t))
            if t['primary']:
                rows.append(f"{z['group']} | {task} | {DESCR[mode]} | {seed} | {t['d']} | {t['r']} | {fmt(t['acc'])} | {fmt(t['pair'])} | {t['flops']} | {t['ms']:.3f}")
        if z['group']=='main' and not z['instability']:results[mode,task,seed]=z
    if data:
        with (ROOT/'all.csv').open('w')as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    wins={}
    for task in ('KIN','Z5','S5'):
        for method in METHODS:
            if method=='B-lin':continue
            if not all((m,task,s)in results for m in (method,'B-lin') for s in SEEDS):continue
            met='pair' if task=='KIN' else 'acc'
            v=[100*(average(results[method,task,s],met)-average(results['B-lin',task,s],met)) for s in SEEDS]
            mu=st.mean(v);w=4.30265273*st.stdev(v)/math.sqrt(3);win=mu>=5 and mu-w>0
            stats.append(f"- {task}, {DESCR[method]} против B-lin, {mu:+.2f} п. п. [{mu-w:+.2f}, {mu+w:+.2f}], выигрыш {'установлен' if win else 'не установлен'}")
            wins[method,task]=win
    if all((t,'KIN')in wins for t in ('own','MLP','L')):
        pred[0]='Выигрыш над B-lin на парах KIN — '+', '.join(DESCR[m]+' '+('есть' if wins[m,'KIN'] else 'не установлен') for m in ('own','MLP','L'))
    def by(m,task,metric):return st.mean(average(results[m,task,s],metric)for s in SEEDS)
    if all(('own',t) in wins for t in ('Z5','S5')):
        pred[1]=f"B-lin на Z5 {fmt(by('B-lin','Z5','acc'))}%, на S5 {fmt(by('B-lin','S5','acc'))}%. Выигрыш own на S5 {'есть' if wins['own','S5'] else 'не установлен'}."
    if all((m,'KIN')in wins for m in ('L','MLP')):
        pred[2]=f"На KIN MLP и L, пары {fmt(by('MLP','KIN','pair'))}% и {fmt(by('L','KIN','pair'))}%, forward {by('MLP','KIN','ms'):.3f} и {by('L','KIN','ms'):.3f} мс."
    if any(z['group']=='main' and z['mode']=='unit'for z in models):
        pred[3]='Численные сбои — '+(', '.join(fail) if fail else 'не наблюдались на выполненных шагах')
    first='Различение порядка обученной B-ov-own по сравнению с B-lin пока не установлено.'
    if wins.get(('own','KIN')):first='Обученная B-ov-own превосходит B-lin на парных вопросах о порядке, полная нечувствительность B-lin к порядку этим не доказана.'
    text=[first,'','# B-ov-own на малых моделях','',state['result'],'',*state['gates'],'',
          'Оракул использует известный граф и автомат, заданный порядком отношений в вопросе. Контроль усредняет независимые степени голов без информации о порядке. Одинаковый прогноз на два разных ответа даёт ноль полных пар. Этот предел не относится к обученному B-lin с контекстными головами.',
          'В проверке с проекторами при κ=1 выход Zᵣ − Z₀ равен (1−2⁻ʳ)(Pᵣ−I)Z₀. Равенство с B-lin относится к нормированному переносу после удаления нулевого шага. В обучении сохранена исходная формула B-ov-own.',
          '','## П1–П4','',*[f'- П{i+1}. {p}'for i,p in enumerate(pred)],'',
          '## Парные сравнения','',*(stats or ['Нет полного набора из трёх seed.']),*fail,'',
          '## Результаты на валидации','','Время на батч из 16, медиана 10 замеров с синхронизацией. FLOPs на токен учитывают матричные произведения. Расходы QR и SVD входят только во время. Сохранены кривые пилота и все множители r в JSON и all.csv.',
          '','Этап | задача | метод | seed | D | r | ответ % | пара % | FLOPs | мс','---|---|---|---:|---:|---:|---:|---:|---:|---:',*rows]
    (ROOT.parent/'REPORT_BOV_SMALL_RU.md').write_text('\n'.join(text)+'\n')
    put(ROOT/'gates.json',state)
def run():
    global LIMIT
    ROOT.mkdir(exist_ok=True,parents=True)
    state=dict(gates=[],result='Проверки начаты')
    clock=ROOT/'deadline.json'
    if not clock.exists():put(clock,dict(end=time.time()+12*3600))
    LIMIT=read(clock)['end']
    try:
        # CPU checks are repeated on the target machine before any CUDA work.
        torch.set_num_threads(1)
        guard();test=checks();rules=audit();o=oracle(512)
        put(ROOT/'cpu.json',dict(checks=test,audit=rules,oracle=o))
        quality=min(z['accuracy'] for z in o)
        state['gates'].append(f"- Ворота 1. Минимум по D1–8 {quality*100:.1f}%, парная точность B-lin на D2–8 {100*st.mean(z['linear_pair']for z in o[1:]):.1f}%. Лучший простой обход {100*max(v for z in rules for k,v in z.items()if k!='depth'):.1f}%.")
        if quality<.95:
            state['result']='Остановка. Требуется исправление оракула.'
            raise AssertionError('oracle gate')
        report(state)
        pilot=[run_model('pilot',v,'KIN',11,3000,2,[1,2]) for v in ('V0','L')]
        passed=True
        for z in pilot:
            scores=[t['acc']for t in z['rows'] if t['primary']]
            passed &= len(scores)==2 and min(scores)>=.90 and not z['instability']
            state['gates'].append(f"- Ворота 2. {z['mode']}, D1 / D2 — "+' / '.join(fmt(v)+'%' for v in scores))
        if not passed:
            state['result']='Остановка на воротах 2. Остались ниже 90% хотя бы на одной глубине. Нулевые ключи замаскированы. Возможные причины включают длину записи семьи и lr. Кривые в pilot_KIN_*.json. Разбор отложен в пункт 14.'
            return
        report(state)
        ladder={m:run_model('ladder',m,'KIN',11,3000,4,[5]) for m in ('O2','O3','O4','B-lin')}
        q={m:average(z,'pair')for m,z in ladder.items()}
        state['gates'].append('- Ворота 3. Парная точность D5 — '+', '.join(m+' '+fmt(v)+'%'for m,v in q.items()))
        if None in q.values() or q['O4']<=q['B-lin']:
            state['result']='Остановка на воротах 3. Преимущество O4 над B-lin на D5 не установлено.'
            return
        report(state)
        for task in ('KIN','Z5','S5'):
            for s in SEEDS:
                for m in METHODS:
                    run_model('main',m,task,s,1500,4 if task=='KIN' else 16,[6,7,8] if task=='KIN' else [32,64])
                report(state)
        state['result']='Основная серия завершена.'
    except TimeoutError:
        state['result']='Достигнут лимит 12 часов. Сохранены завершённые запуски и кривые текущего.'
    except Exception as e:
        state['result']='Расчёт остановлен из-за ошибки '+type(e).__name__
        raise
    finally:report(state)
if __name__=='__main__':run()
