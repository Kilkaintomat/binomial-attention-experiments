"""Report validation measurements only after every runnable job finished."""
from baseS import *
from collections import defaultdict
from PIL import Image,ImageDraw,ImageFont
def group_mean(rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k]for k in keys)].append(row)
    result=[]
    for group,items in groups.items():
        entry=dict(zip(keys,group))
        for field in metrics:entry[field]=mean([float(v[field])for v in items])
        entry['seeds']=len({r['seed']for r in items});result.append(entry)
    return result
def plot(dest,title,subtitle,xlabel,lines,scale=None,marks=None):
    if not lines:return
    img=Image.new('RGB',(1520,884),'#F7F9FD');d=ImageDraw.Draw(img)
    main='#15263B';dim='#43556F'
    palette=['#1264AB','#C35116','#038371','#7C4CAA','#9F346B','#648120','#275E72','#AE760B']
    def font(n,b=False):
        try:return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold'if b else '')+'.ttf',n)
        except OSError:return ImageFont.load_default(size=n)
    def txt(x,y,s,n,color=main,b=False,anchor='lm'):d.text((x,y),s,font=font(n,b),fill=color,anchor=anchor)
    txt(64,55,title,36,b=True);txt(64,105,subtitle,23,dim)
    xs=sorted({x for line in lines.values()for x in line});ys=[y for line in lines.values()for y in line.values()]
    left,right,top,bottom=110,1440,233,764
    lo,hi=scale or (min(0.,min(ys)),max(.01,max(ys)*1.06))
    X=lambda x:left+(right-left)*(x-xs[0])/max(1,xs[-1]-xs[0])
    Y=lambda v:bottom-(bottom-top)*(v-lo)/(hi-lo)
    for x in marks or []:
        if xs[0]<=x<=xs[-1]:d.rectangle((X(x)-11,top,X(x)+11,bottom),fill='#E0EAFB')
    for j in range(6):
        v=lo+j*(hi-lo)/5;y=Y(v)
        d.line((left,y,right,y),fill='#CDD8E7',width=2);txt(left-18,y,f'{v:.2f}',20,dim,anchor='rm')
    for k,x in enumerate(xs):
        if len(xs)>20 and k%2 and x!=xs[-1]:continue
        txt(X(x),bottom+32,str(x),20,dim,anchor='mm')
    for j,(name,series)in enumerate(lines.items()):
        col=palette[j%len(palette)];xx=72+356*(j%4);yy=152+36*(j//4)
        d.line((xx,yy,xx+38,yy),fill=col,width=5);txt(xx+51,yy,name,19,col,True)
        pts=[(X(x),Y(v))for x,v in sorted(series.items())]
        if len(pts)>1:d.line(pts,fill=col,width=5,joint='curve')
        for x,y in pts:d.ellipse((x-5,y-5,x+5,y+5),fill=col)
    txt((left+right)//2,848,xlabel,23,dim,anchor='mm')
    img.save(dest)
def report(root,home):
    stamp=now()[:10].replace('-','')
    title='# Устойчивость внимания в повторяющихся блоках'
    body=[];graphs=[];summaries=[];lines=[];add=body.append
    records=defaultdict(list);missing=[]
    for p in sorted(root.glob('*/spec.json')):
        cfg=read(p);d=p.parent
        if not read(d/'done.json'):missing.append(d.name);continue
        if cfg['kind']=='train':continue
        for f in ('attention','linear','states','accuracy','layers'):
            for z in rows(d/(f+'.csv')):
                records[f].append(dict(model=cfg.get('label',cfg['family']),family=cfg['family'],task=cfg.get('task','VT'),seed=cfg['seed'],T0=cfg.get('T',0),**z))
    for f,items in records.items():table(root/(f+'.csv'),items)
    def fig(name,*args):
        f=root/(name+'.png');plot(f,*args)
        if f.is_file():graphs.append('!['+args[0]+']('+str(f.relative_to(home))+')')
    inventory=rows(root/'inventory.csv')
    add('## Модели и данные')
    add('Валидация, по 256 примеров на задачу. На VT используются 128 вопросов каждого порядка. На Maze метрика — полное совпадение множества клеток пути. Одинаковые входы используются при всех вмешательствах.')
    add('| Модель | Статус |\n|---|---|\n'+'\n'.join('| '+v['model']+' | '+v['decision']+' |' for v in inventory))
    if missing:add('Не завершены задания '+', '.join(missing)+'.')
    add('## П1–П3. Итерации и замена хвоста')
    sel=lambda k:[r for r in records[k] if r['group']=='all']
    cfgkeys=['family','task','T0']
    ag=group_mean([r for r in sel('attention')if r['adjacent']=='1'],cfgkeys+['T','t'],['tv','argmax','fro'])
    fun=group_mean(sel('accuracy'),cfgkeys+['T','op','m'],['acc','loss_pp','baseline'])
    step=group_mean([r for r in sel('linear')if r['slot']=='2'],cfgkeys+['t'],['unexplained','cos_linear'])
    table(root/'adjacent.csv',ag);table(root/'interventions.csv',fun);table(root/'linear_summary.csv',step)
    def yn(ok):return 'да' if ok else 'нет'
    for family,task,t0 in sorted({tuple(r[k]for k in cfgkeys)for r in fun}):
        match=lambda r:r['family']==family and r['task']==task and r['T0']==t0
        name={'graph':'Графовая Maze','text':'Текстовая Maze','vt':'VT с маской'}[family]+' '+dict(maze8='8×8',maze12='12×12',d4='D4',d8='D8')[task]
        sub=name+' · среднее по головам и повторам'
        prefix=f'{family}_{task}_{t0}'
        long=[r for r in ag if match(r)and int(r['T'])==2*int(t0)]
        if long:
            fig(prefix+'_tv','Как меняются строки внимания',sub,'Итерация t, сравнение с t + 1',
                {'TV':{int(z['t']):z['tv']for z in long},'Совпадение argmax':{int(z['t']):z['argmax'] for z in long}},(0,1))
        fig(prefix+'_linear','Остаток после вычитания вклада внимания',name+' · полный шаг двух блоков','Итерация t',
            {'‖Δ − L‖ / ‖Δ‖':{int(z['t']):z['unexplained']for z in step if match(z)}})
        chart={}
        for H in (int(t0),2*int(t0)):
            aa=[r for r in ag if match(r) and int(r['T'])==H]
            af=[r for r in fun if match(r) and int(r['T'])==H]
            base=next(r for r in af if r['op']=='baseline');acc=base['acc']
            for op,lab in [('freeze','Фиксация'),('transport','Перенос')]:
                chart[f'{lab} · T={H}']={int(r['m']):r['acc'] for r in af if r['op']==op}
            chart[f'Исходная · T={H}']={i:acc for i in (1,H)}
            late=[v for v in aa if int(v['t'])>=4]
            early=[v for v in aa if int(v['t'])<=2]
            tv=mean([v['tv']for v in late]);hit=mean([v['argmax']for v in late])
            onset=next((k for k in range(1,H) if all(v['tv']<.1 and v['argmax']>.9 for v in aa if int(v['t'])>=k)),None) if aa else None
            checks=[v for v in af if v['op']!='baseline'and int(v['m'])in (2,3)and int(v['m'])<H]
            freeze=max([H-int(v['m'])for v in af if v['op']=='freeze'and v['loss_pp']<=0]or[0])
            shortcut=max([H-int(v['m'])for v in af if v['op']=='transport'and v['loss_pp']<=0]or[0])
            p1=yn(tv<.1 and hit>.9) if late else 'мало шагов'
            p2=yn(all(v['loss_pp']<=(5 if v['op']=='freeze'else 10) for v in checks))if len(checks)==4 else 'мало шагов'
            p3=yn(mean([v['tv']for v in early])>.2) if len(early)==2 else 'мало шагов'
            label=f'{name}, T={H}'
            lines.append(f"| {label} | {base['seeds']} | {acc:.2%} | {f'{tv:.3f}' if late else '—'} | {f'{hit:.3f}' if late else '—'} | {onset or '—'} | {freeze} | {shortcut} | {p1} / {p2} / {p3} |")
            if task=='maze8'and H==int(t0):
                stable=('критерий устойчивости выполнен с итерации '+str(onset)) if onset else 'устойчивый участок не найден'
                caveat=' при низкой исходной точности' if acc<.8 else ''
                summaries.append(f'{label} — {stable}, без снижения средней точности можно заменить переносом {shortcut} из {H} повторов{caveat}')
        fig(prefix+'_accuracy','Точность при замене хвоста петли',name+' · все 256 примеров','Число неизменённых итераций m',chart,(0,1))
    add('В таблице приведены средние TV и argmax для соседей с t ≥ 4. Начало устойчивости требует обеих границ П1 вплоть до конца петли. Столбцы «Фикс.» и «Перенос» показывают максимальное число заменённых повторов без снижения средней точности среди проверенных m. В последнем столбце допустимые потери для П2 составляют 5 и 10 п. п. Гипотезы относятся к Maze 8×8, остальные строки диагностические.')
    if lines:add('| Условие | Seed | База | TV | Argmax | Начало | Фикс. | Перенос | П1 / П2 / П3 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n'+'\n'.join(lines))
    add('## П4. Контроль Qwen')
    curves=defaultdict(dict);marks=[]
    for family in ('qwen35','qwen17'):
        tag='Qwen3.5-2B' if family=='qwen35'else 'Qwen3-1.7B'
        for dep in ('4','8'):
            for group in ('all','question'):
                values=[v for v in records['layers']if v['family']==family and v['depth']==dep and v['group']==group]
                if not values:continue
                if family=='qwen35':marks=[int(v['layer'])for v in values if v['type']=='full']
                z={int(v['layer']):float(v['cosine'])for v in values}
                n=len(z);mid=mean([z[i] for i in range(n//4,3*n//4)])
                start=mean([z[0],z[1]]);end=mean([z[n-2],z[n-1]])
                curves[group][tag+' D'+dep]=z
                add(f'{tag}, D{dep}, '+('все позиции' if group=='all' else 'вопрос')+f' — начало {start:.3f}, середина {mid:.3f}, конец {end:.3f}. П4 — '+yn(mid>.9 and mid-max(start,end)>=.03)+'.')
    for group,z in curves.items():fig('qwen_'+group,'Косинус остаточного потока по слоям',('Позиция вопроса' if group=='question' else 'Все позиции')+' · полосами отмечено полное внимание Qwen3.5','Номер слоя',z,(min(.7,min(min(k.values())for k in z.values())),1),marks)
    add('Слои полного внимания Qwen3.5 по нумерации с нуля — '+str(marks)+'. Косинус состояния не измеряет сходство матриц внимания при разных проекциях Q и K.')
    add('## Графики и таблицы')
    add('Отношение ‖Δ − L‖ / ‖Δ‖ измеряет необъяснённый остаток и может превышать единицу. Для полного повтора L суммирует оба последовательных вклада внимания. В таблице linear.csv позиции 0 и 1 обозначают отдельные блоки, 2 — весь повтор. В accuracy.csv приведены также короткие и длинные пути, а для VT — оба порядка. Одинаковая точность может скрывать смену ответов. Потери и приобретения указаны отдельно.')
    add('Замену хвоста считаем одним проходом по двум блокам с сохранёнными матрицами внимания, новыми значениями и r = 2(T − m), без MLP. При m = T сохраняется исходная модель. Для разных горизонтов и наборов сравнения выполняются отдельно.')
    main=' · '.join(summaries) if summaries else 'Данных Maze недостаточно для проверки устойчивости.'
    write(home/f'REPORT_ATTN_STABILITY_{stamp}_RU.md','\n\n'.join([title,'**Вывод.** '+main+'.',*body,*graphs])+'\n')
