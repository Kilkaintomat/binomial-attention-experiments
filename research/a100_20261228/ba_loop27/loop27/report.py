from .base import *
from .evalmaze import export,key,budget
from .speed import export_time
def avg(v):return float(np.mean(v))
def fmt(x):return '—' if x is None else f'{x:.2f}'
def stats(values):
    n=len(values)
    critical={5:2.7764451051977987,10:2.2621571628540993}[n]
    mu=avg(values);d=critical*float(np.std(values,ddof=1))/math.sqrt(n)
    return dict(n=n,mean=mu,median=float(np.median(values)),lower=mu-d,upper=mu+d)
def paired(a,b,name,size,metric):
    seeds=sorted(set(a)&set(b))
    if len(seeds) not in (5,10):raise ValueError((name,seeds))
    d=[a[s]-b[s] for s in seeds]
    z=stats(d)
    return dict(comparison=name,size=size,metric=metric,seeds=' '.join(map(str,seeds)),
           left=avg(list(a[s] for s in seeds)),right=avg(list(b[s] for s in seeds)),
           differences=' '.join(fmt(v) for v in d),**z,
           decision='не хуже в пределах 5 п. п.' if z['lower']>-5 else 'хуже более чем на 5 п. п.' if z['upper']< -5 else 'не установлено')
def show(z):
    return f"{z['comparison']}, {z['size']} | {z['n']} | {z['left']:.2f} | {z['right']:.2f} | {z['mean']:+.2f} [{z['lower']:+.2f}, {z['upper']:+.2f}] | {z['median']:+.2f} | {z['differences']} | {z['decision']}"
def markdown_table(rows):
    return ['Сравнение | n | Слева, % | Справа, % | Δ и 95% ДИ, п. п. | Медиана Δ | Все Δ | Вывод',
            '---|---:|---:|---:|---:|---:|---|---']+[show(z) for z in rows]
def choice(tag,m,side):
    return read(OUT/f'selection_{tag}.json')[f'{m}/{side}']['choice']
def fixed(m,size,axis='r'):
    if m=='R64-short':m=R
    t,r=NATIVE[m]
    if size==8:return key(t,r,False,False)
    if m==R or axis=='T':return key(t*2,r,True,False)
    return key(t,r*2,True,False)
def training_rows():
    rows=[]
    for m in (R,F,M):
        for s in S:
            d=archive_path(m,s);v=read(d/'result.json')
            rows.append(dict(model=m,seed=s,label=m,steps=v.get('step'),lr=read(d/'config.json')['lr'],
                             training_seconds=v.get('training_seconds'),device='3090',sha=sha(d/'checkpoint_best.pt')))
    for p in (OUT/'train').glob('*/*/result.json'):rows.append(dict(read(p),device='A100'))
    for p in (OUT/'er/runs/final/er').glob('*/*/*/result.json'):
        v=read(p);rows.append(dict(model='Loop4x4',label='Loop4x4',seed=v['config']['seed'],lr=v['config']['lr'],steps=v['step'],
                    training_seconds=v['times']['training_seconds'],device='A100',sha=sha(p.parent/'checkpoint_best.pt')))
    table(OUT/'training.csv',rows)
    return rows
def timings(rows):
    times=export_time()
    ratios=[];curves=[];matched=[]
    groups={}
    for v in times:
        if v['mask_agreement']<.999 and v['mode']!='raw':continue
        for group in (['raw','best'] if v['mode']=='raw' else ['best']):
            k=(v['size'],v['batch'],v['reach'],v['task'],group,v['model'])
            if k not in groups or v['median_ms']<groups[k]['median_ms']:groups[k]=v
    for (sz,b,d,task,mode,m),v in groups.items():
        ref=groups.get((sz,b,d,task,mode,R))
        if m!=R and ref and d in (64,128):
            ratios.append(dict(size=sz,batch=b,reach=d,task=task,version=mode,model=m,variant=v['mode'],
                  loop_variant=ref['mode'],ratio=ref['median_ms']/v['median_ms'],loop_ms=ref['median_ms'],ms=v['median_ms']))
        if sz==32 or m not in (F,R) or task!='forward' or mode!='raw':continue
        for sc in ([True,False] if sz!=8 else [False]):
            for split in (['validation','confirm'] if sz!=8 else ['validation']):
                vals=[z['solved'] for z in rows if z['model']==m and z['seed'] in S and z['dataset']==split+str(sz)
                       and z['reach']==d and z['scale']==sc]
                if len(vals)!=5:continue
                curves.append(dict(size=sz,batch=b,split=split,scaled=sc,reach=d,model=m,ms=v['median_ms'],solved=avg(vals)))
    for v in curves:
        if v['model']!=F:continue
        candidates=[x for x in curves if x['model']==R and x['split']=='validation' and x['ms']<=v['ms']
                      and all(x[k]==v[k] for k in ('scaled','size','batch'))]
        best=max(candidates,key=lambda x:x['solved']) if candidates else None
        match=next((x for x in curves if best and x['reach']==best['reach'] and x['model']==R
                   and all(x[k]==v[k] for k in ('scaled','size','batch','split'))),None)
        matched.append(dict(v,loop_T=match['reach'] if match else None,loop_ms=match['ms'] if match else None,
                            loop_solved=match['solved'] if match else None))
    table(OUT/'speedup.csv',ratios);table(OUT/'curves.csv',curves);table(OUT/'matched_forward.csv',matched)
    if curves:plot(curves)
    return groups,ratios
def plot(curves):
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    image=Image.new('RGB',(1560,800),'white');draw=ImageDraw.Draw(image)
    for i,sz in enumerate((8,12,16)):
        for j,b in enumerate((1,64)):
            data=[x for x in curves if x['batch']==b and x['size']==sz and x['scaled']==(sz!=8)
                  and x['split']==('validation' if sz==8 else 'confirm')]
            if not data:continue
            xmax=max(z['ms'] for z in data)
            left=70+510*i;bottom=337+385*j
            draw.text((left,bottom-320),f'{sz}×{sz}   batch {b}   '+('val' if sz==8 else 'confirm'),font=font,fill='#17263b')
            for val in (0,25,50,75,100):
                y=bottom-2.55*val;draw.line([left,y,left+400,y],fill='#dce7ea')
                draw.text((left-45,y-10),str(val),fill='#384153',font=font)
            for name,col in ((R,'#994424'),(F,'#056b81')):
                points=sorted([(left+390*z['ms']/xmax,bottom-2.55*z['solved'],z['reach']) for z in data if z['model']==name])
                if len(points)>1:draw.line([p[:2] for p in points],fill=col,width=3)
                for x,y,d in points:
                    draw.ellipse((x-4,y-4,x+4,y+4),fill=col)
                    draw.text((x-8,y+5 if name==R else y-23),str(d),fill=col,font=font)
            draw.text((left,bottom+24),f'0                 forward, мс                   {xmax:.1f}',font=font,fill='#384153')
    draw.text((55,768),'По вертикали — полные решения, %. Подписи точек показывают дальность.',fill='#17263b',font=font)
    draw.text((1000,768),'R64-one',fill='#994424',font=font);draw.text((1200,768),'F4-graph',fill='#056b81',font=font)
    image.save(OUT/'curves.png')
def report(stage):
    rows=export();tr=training_rows();cur=budget()
    values={(z['model'],z['seed'],z['size'],z['dataset'],z['setting']):z for z in rows}
    pairs=[];orders=[(F,R),(M,R)]
    if (OUT/'selection_short.json').exists():orders.append((F,'R64-short'))
    if (OUT/'selection_B.json').exists():orders.extend([(Y,R),(X,R),(F,Y)])
    def vec(m,seeds,sz,k,metric='solved'):
        ds=('validation' if sz==8 else 'confirm')+str(sz)
        return {s:values[m,s,sz,ds,k][metric] for s in seeds}
    for l,r in orders:
        for sz in (12,16,8):
            for name in (['native'] if sz==8 else ['scaled128','native','validation_best']+(['grow_T'] if l in (X,Y) or r==Y else [])):
                def setting(m):
                    if name=='native':return fixed(m,8)
                    if name=='validation_best':return choice('short' if m=='R64-short' else 'B' if m in (X,Y) else 'A',m,sz)
                    return fixed(m,sz,'T' if name=='grow_T' and m in (X,Y) else 'r')
                for seeds in ([S,S+EX] if stage=='E' and {l,r}<={F,Y,R} and name!='validation_best' else [S]):
                    for metric in ('solved','f1'):
                        a=vec(l,seeds,sz,setting(l),metric);b=vec(r,seeds,sz,setting(r),metric)
                        pairs.append(dict(paired(a,b,f'{l} − {r} {name}',sz,metric),left_setting=setting(l),right_setting=setting(r)))
    table(OUT/'paired_maze.csv',pairs)
    er=[]
    if (OUT/'er_per_seed.csv').exists():
        data=list(csv.DictReader((OUT/'er_per_seed.csv').open()))
        for n in (32,64,128):
            for k in (1,2,4,8):
                def scores(m):
                    return {int(z['seed']):float(z['balanced_accuracy']) for z in data if z['model']==m and int(z['n'])==n and int(z['factor'])==k}
                for l,r in [('Loop4x4','R16-one'),('F4-bin','R16-one'),('F4-bin','Loop4x4')]:
                    er.append(paired(scores(l),scores(r),f'{l} − {r} ×{k}',n,'balanced_accuracy'))
        table(OUT/'paired_er.csv',er)
    speeds,ratios=timings(rows) if stage!='A' else ({},[])
    summary=['# Loop vs Binomial · блок '+stage,'',
        'Модель | Параметры | 8×8 val | 12×12 | 16×16 | Обучение, с (GPU) | Forward, мс | Пик forward / train, MiB',
        '---|---:|---:|---:|---:|---|---:|---:']
    tags=list(dict.fromkeys([R,F,M]+[x for p in orders for x in p]))
    for m in tags:
        seeds=S+EX if stage=='E' and m in (F,R,Y) else S
        z=next(z for z in rows if z['model']==m)
        qs=[avg(list(vec(m,seeds,size,fixed(m,size)).values())) for size in (8,12,16)]
        sec=[]
        for device in ('3090','A100'):
            vv=[w['training_seconds'] for w in tr if w['label']==m and w['device']==device and w.get('training_seconds')]
            if vv:sec.append(f'{np.median(vv):.1f} ({device})')
        fw=speeds.get((8,64,64,'forward','raw',m),{});tw=speeds.get((8,64,64,'train','raw',m),{})
        mem=lambda z:fmt(z.get('peak_bytes')/2**20 if z else None)
        summary.append(f"{m} (n={len(seeds)}) | {z['params']} | "+' | '.join(map(fmt,qs))+' | '+(' / '.join(sec) or '—')+' | '+fmt(fw.get('median_ms'))+' | '+mem(fw)+' / '+mem(tw))
    def primary(sz):
        return [v for v in pairs if v['size']==sz and v['metric']=='solved' and v['comparison']==f'{F} − {R} '+('scaled128' if sz>8 else 'native')][-1]
    core=[primary(s) for s in (8,12,16)]
    speed=['Предстоит измерить на A100.']
    if ratios:
        speed=[f"{v['task']} ×{v['ratio']:.2f}" for v in ratios if v['size']==8 and v['batch']==64 and v['reach']==64 and v['model']==F and v['version']=='raw']
    summary+=['','1. Качество на независимой валидации 8×8. '+core[0]['decision']+f", Δ {core[0]['mean']:+.2f} п. п.",
        '2. Скорость F4 относительно R64 при B64, 8×8 и дальности 64. '+', '.join(speed),
        '3. Перенос на новые DFS. '+', '.join(f"{z['size']}×{z['size']} — {z['decision']}" for z in core[1:])+'.','',
        'Вывод ограничен проходом по связям. На судоку looped решал 94,8%, перенос 5,2%, перенос с внутренним MLP 39,0%.','',
        'В таблице показаны полные решения в процентах. Для 8×8 взят родной горизонт, для confirm12 и confirm16 дальность 128 с приведёнными координатами и ростом r у Loop-B. У MAGNA здесь α=0,15. Длительности обучения даны раздельно по устройствам, MAGNA с остальными по времени не сравнивается. Время и память одного батча относятся к исходному коду, 8×8, B64. До блока B замеры Loop-B используют общий блок R64.','',
        '## Основные сравнения','']+markdown_table(core)+['',
        'Парный 95% t-интервал по seed. Порог −5 п. п. зафиксирован до запуска. Порядок seed 11, 23, 37, 53, 71, далее 83, 97, 109, 127, 139 при n=10. Старые тесты используются только для сверки.','',
        'Контроль DFS8 на A100 прошёл для всех пяти seed. На локальном CPU обнаружено одно несовпадение из 320 000 бит, seed 23. Правка T=64 оставляет логиты на CPU без изменений.','',
        f"Ноябрьская валидация при одинаковом времени обучения на 3090. F4 {avg([v['F4_val'] for v in cur]):.2f}%, R64 {avg([v['R64_val'] for v in cur]):.2f}%. У R64 исходное расписание на 30 тысяч шагов. Это сравнение по сохранённым точкам кривой.",
        '', '## Дополнительные сравнения','']+markdown_table([z for z in pairs if z['metric']=='solved' and z not in core])
    if ratios:
        summary+=['','## Время на A100','','Отношение медиан R64 / вариант. Значение выше 1 означает ускорение. В режиме best взят минимум медиан среди корректных вариантов каждой модели. Все замеры, включая расхождения и ошибки, сохранены отдельно.','',
                  'Модель | B | Дальность | Режим | Измерение | 8 | 12 | 16 | 32','---|---:|---:|---|---|---:|---:|---:|---:']
        for k in sorted(set((z['model'],z['batch'],z['reach'],z['version'],z['task']) for z in ratios)):
            v={z['size']:z['ratio'] for z in ratios if (z['model'],z['batch'],z['reach'],z['version'],z['task'])==k}
            summary.append(' | '.join(map(str,k))+' | '+' | '.join(fmt(v.get(s)) for s in (8,12,16,32)))
        summary+=['','![Время и полные решения](curves.png)','',
        'Для каждой точки F4 горизонт R64 выбран на валидации из тех, что укладываются в то же время при том же масштабе координат. Прочерк означает, что даже T=32 не уложился.','',
        'Размер | B | r F4 | F4, % | T R64 | R64, %','---|---:|---:|---:|---:|---:']
        for z in csv.DictReader((OUT/'matched_forward.csv').open()):
            if z['split']=='confirm' and z['scaled']=='True' and z['reach']=='128':
                summary.append(f"{z['size']} | {z['batch']} | 32 | {float(z['solved']):.2f} | "+(z['loop_T'] or '—')+' | '+(fmt(float(z['loop_solved'])) if z['loop_solved'] else '—'))
        summary+=['',f"Число неудачных ячеек времени — {len(list((OUT/'time_errors').glob('*.json')))}. На 32×32 для обучения при B64 использован пересчёт активаций у всех моделей."]
    if er:summary+=['','## ER, сбалансированная точность','']+markdown_table(er)
    summary+=['','Все варианты и разбиения по длине приведены в maze_per_seed.csv и maze_by_length.csv. Полные парные интервалы, включая F1, находятся в paired_maze.csv. Контрольные суммы весов и время обучения по каждому seed находятся в training.csv и таблицах оценок.']
    txt(OUT/'REPORT_LOOP_VS_BINOMIAL_RU.md','\n'.join(summary)+'\n')
    if stage=='A':
        short=summary[:summary.index('## Дополнительные сравнения')]
        short+=['## Родные горизонты, исходные координаты','']+markdown_table([p for p in pairs if p['metric']=='solved' and p['size']>8 and p['comparison']==f'{F} − {R} native'])
        txt(OUT/'REPORT_A_RU.md','\n'.join(short)+'\n')
