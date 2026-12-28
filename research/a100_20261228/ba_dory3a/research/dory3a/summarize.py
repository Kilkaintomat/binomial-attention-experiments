"""Paired example bootstrap and interpolation of the native time/quality curve."""
from pathlib import Path
import csv, json, statistics as st, sys
import numpy as np
from xml.sax.saxutils import escape
from evaluate import SHAPES,TASKS,grid
from diagnostics import write

O=Path('results')
FULL=[f'FULL({i})' for i in range(1,5)]

def read(name):
    f=O/name
    if not f.exists():return {}
    return json.loads(f.read_text())

def lohi(x):
    return [float(a) for a in np.percentile(x,[2.5,97.5])]

def frontier(times,qual,point,sign):
    if not all(k in times and k in qual for k in FULL) or point not in times:return None
    curve=sorted((times[k],k) for k in FULL)
    t=times[point]
    if t<curve[0][0] or t>curve[-1][0]:return None
    points=[]
    for tm,k in curve:
        if points and sign*qual[k][0]<=sign*qual[points[-1][1]][0]:continue
        if points and tm==points[-1][0]:points.pop()
        points.append((tm,k))
    a,l=max(row for row in points if row[0]<=t)
    b,r=next((row for row in points if row[0]>t),(a,l))
    f=(t-a)/(b-a) if b>a else 0.
    gain=sign*(qual[point]-((1-f)*qual[l]+f*qual[r]))
    return dict(left=l,right=r,fraction=f,advantage=gain[0],low=lohi(gain[1:])[0],high=lohi(gain[1:])[1])

def plot(times,qual):
    families={'FULL':'#182c43','LASTKV':'#975197','FREEZE':'#8c7968','TAIL-A':'#c75017','TAIL-AG':'#007764','TAIL-BIN':'#2f75bf'}
    keys=[k for k in times if k in qual]
    if not set(FULL).issubset(keys):return
    xmax=max(times[k] for k in keys)*1.09
    ymin=min(qual[k][0] for k in keys)
    ymax=max(qual[k][0] for k in keys)
    step=max(ymax-ymin,.001)
    xx=lambda z:85+760*z/xmax
    yy=lambda z:123+320*(z-ymin)/step
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="535" viewBox="0 0 920 535" font-family="sans-serif" font-size="14" fill="#182c43">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="34" y="33" font-weight="bold" font-size="20">Dory2.0 4B · BPB на 1 024 токенах · ниже BPB лучше</text>']
    for i,(fam,c) in enumerate(families.items()):
        svg.append(f'<circle cx="{50+i*145}" cy="68" r="5" fill="{c}"/><text x="{61+i*145}" y="73">{fam}</text>')
    for i in range(6):
        z=ymin+step*i/5
        svg.append(f'<path d="M85 {yy(z)} H860" stroke="#dee6ea"/><text x="23" y="{yy(z)+5}">{z:.3f}</text>')
        tt=xmax*i/5
        svg.append(f'<text x="{xx(tt)-12}" y="481">{tt:.2f}</text>')
    svg.append('<text x="315" y="518">Время относительно FULL(4), батч 1</text>')
    pts=[]
    for k in sorted(FULL,key=times.get):
        if not pts or qual[k][0]<qual[pts[-1]][0]:pts.append(k)
    xy=' '.join(f'{xx(times[k])},{yy(qual[k][0])}' for k in pts)
    svg.append(f'<polyline points="{xy}" stroke="#182c43" fill="none" stroke-width="2"/>')
    for k in keys:
        x,y=xx(times[k]),yy(qual[k][0])
        color=families[k.split('(')[0]]
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white"><title>{escape(k)} · {qual[k][0]:.6f} BPB · {times[k]:.4f}×</title></circle>')
        if k in FULL:svg.append(f'<text x="{x-13}" y="{y-11}">k={k[5]}</text>')
    (O/'frontier.svg').write_text('\n'.join(svg+['</svg>']))

def stats():
    tm={shape:{} for shape in SHAPES}
    if (O/'timing.csv').exists():
        for r in csv.DictReader((O/'timing.csv').open()):
            tm[int(r['batch']),int(r['length'])][r['point']]=float(r['median_ms'])
    summary=[];matched=[];pairs=[];primary={};diffs=[]
    pts=grid(read('gate.json').get('short',False))
    for task in TASKS:
        qual={}
        sign=-1 if task.startswith('bpb') else 1
        for p in pts:
            file=O/'paired'/(p.name+'__'+task+'.npz')
            if not file.exists():continue
            with np.load(file) as data:
                num=data['arr_0'].astype(float);den=data['arr_1'].astype(float)
                logp=float(np.mean(data['arr_2'])) if 'arr_2' in data else ''
            n=len(num)
            if not qual:
                rng=np.random.default_rng(31227)
                weights=np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,2000)]).astype(float)
            assert weights.shape[1]==n and np.all(den>0)
            q=(weights@num)/(weights@den)
            qual[p.name]=q
            low,high=lohi(q[1:])
            summary.append(dict(point=p.name,task=task,n=n,unit='BPB' if sign<0 else 'accuracy',
                                value=q[0],low=low,high=high,mean_target_loglik=logp))
        for key,q in qual.items():
            for base in FULL:
                if base not in qual: continue
                delta=sign*(q-qual[base])
                low,high=lohi(delta[1:])
                pairs.append(dict(task=task,point=key,control=base,advantage=delta[0],low=low,high=high))
            for (b,t),times in tm.items():
                if task.startswith('bpb') and task!='bpb'+str(t):continue
                if key not in times or FULL[-1] not in times:continue
                result=frontier(times,qual,key,sign)
                matched.append(dict(task=task,point=key,batch=b,length=t,relative_ms=times[key]/times[FULL[-1]],
                    value=q[0],**(result or {k:'' for k in ('left','right','fraction','advantage','low','high')})))
        if task=='bpb1024':
            primary=qual
            for key,v in qual.items():
                if key.endswith(',a)') and key[:-2]+'b)' in qual:diffs.append(qual[key[:-2]+'b)']-v)
    if summary:write(O/'quality.csv',summary)
    if matched:write(O/'matched.csv',matched)
    if pairs:write(O/'paired_vs_full.csv',pairs)
    times=tm[1,1024]
    if FULL[-1] in times:plot({k:v/times[FULL[-1]] for k,v in times.items()},primary)
    main=[r for r in matched if r['task']=='bpb1024' and r['batch']==1 and r['point'].startswith('TAIL') and r['low']!='']
    return primary,times,main,diffs,len(summary),sum(map(len,tm.values()))

def report(status):
    gate=read('gate.json')
    q,t,main,diffs,n,m=stats()
    pts=grid(gate.get('short',False))
    observed=sorted([r for r in main if r['advantage']>0],key=lambda r:-r['advantage'])
    reliable=[r for r in observed if r['low']>0]
    stable='Нет данных.'
    if gate:
        stable=' '.join(f"{i}→{i+1} TV {gate['tv'+str(i)]:.4f}, argmax {100*gate['hit'+str(i)]:.2f}%." for i in (1,2,3))
    def diff(a,b):
        if a not in q or b not in q:return 'Оценок нет.'
        d=(q[a]/q[b]-1)*100
        l,h=lohi(d[1:])
        return f'{d[0]:+.3f}% BPB [{l:+.3f}, {h:+.3f}].'
    benefit=('Выше линии FEWER по оценке — '+str(len(observed))+', с положительной нижней границей — '+str(len(reliable))+'.') if main else 'Сопоставимых точек пока нет.'
    a='TAIL-A(2,2,a)';ag='TAIL-AG(2,2,a)'
    keep='Для вывода не хватает парных оценок.'
    if ag in q and a in q:
        keep='Изменение BPB при возврате GDP к TAIL-A(2,2,а) — '+diff(ag,a)+' Отдельный возврат только MLP в сетке не предусмотрен.'
    lines=['# Пункт 3a · Dory2.0 4B BF16','',f'1. Динамика внимания. {stable}',f'2. Равное время. {benefit}',f'3. Состав шага. {keep}','',
           f'Статус выполнения — {status}. Закончено {n} из {len(pts)*len(TASKS)} оценок качества, {m} из {len(pts)*4} измерений времени.',
           'Пустые ячейки соответствуют незавершённым измерениям. Закрытые тесты VT не использовались.','',
           '## Предсказания и ограничения','']
    if gate:
        pd1=all(gate['tv'+str(i)]<.05 and gate['hit'+str(i)]>.90 for i in (2,3))
        lines+=['ПD1 — '+('да.' if pd1 else 'нет.')+f" У {gate['moving']} из 72 голов TV(2,3) выше 0,10. Проекция L на Δ равна {gate['projection']:.4f}. Сетка "+('сокращена.' if gate['short'] else 'полная.'),'']
    lines+=['ПD2. FREEZE(2) к FULL(4) — '+diff('FREEZE(2)',FULL[-1]),'','ПD3. TAIL-A(2,2,а) к FULL(2) — '+diff(a,FULL[1]),'']
    pa=next((r for r in main if r['point']==ag),None)
    lines+=['ПD4. '+(f"Выигрыш TAIL-AG в BPB {pa['advantage']:+.5f} [{pa['low']:+.5f}, {pa['high']:+.5f}]. Между FULL(2) и FULL(3) по времени — "+('да.' if t[FULL[1]]<t[ag]<t[FULL[2]] else 'нет.') if pa else 'Сопоставимой точки нет.'),'']
    if diffs:
        d=np.mean(diffs,0);l,h=lohi(d[1:])
        lines+=[f'ПD5. Среднее BPB(б) − BPB(а) по {len(diffs)} полным парам — {d[0]:+.5f} [{l:+.5f}, {h:+.5f}].','']
    else:lines+=['ПD5. Полных пар нет.','']
    lines+=['## Основное сравнение','',
        'BPB на 500 документах по 1 024 токена, время при батче 1. Меньший BPB лучше. Для других размеров см. CSV. Бутстреп парный, 2 000 повторов по одним документам. Время в бутстрепе фиксировано. Поправки за перебор нет.','',
        'Нативная проверка использует методы из закреплённой ревизии vLLM с адаптером одноразового prefill. LASTKV перезаписывает один слот на каждом обороте. В пределах одного цельного запроса нет старого префикса, по которому режимы кэша могут разойтись. Эффект при декодировании здесь не измерен.','']
    if (O/'frontier.svg').exists():lines+=['![Время и BPB](frontier.svg)','']
    lines+=['| Вариант | BPB | Время, мс |','|---|---:|---:|']
    for p in pts:
        key=p.name
        bp=f'{q[key][0]:.6f}' if key in q else '—'
        ms=f'{t[key]:.2f}' if key in t else '—'
        lines.append(f'| {key} | {bp} | {ms} |')
    lines+=['','Dory входит в этап 17.0. '+('Есть точка для 17.2–17.3.' if observed else 'Допуск к 17.2–17.3 пока не получен.')]
    (O/'REPORT_DORY_TRANSPORT_RU.md').write_text('\n'.join(lines)+'\n')
    (O/'stage17.json').write_text(json.dumps(dict(model='Dory2.0-4B-BF16',include_17_0=True,
        eligible_17_2_17_3=bool(observed),positive=observed,confirmed=reliable),indent=2))
if __name__=='__main__':report(sys.argv[1])
