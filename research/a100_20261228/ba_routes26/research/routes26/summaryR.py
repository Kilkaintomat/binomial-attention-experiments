"""Generate validation-only summaries from individual result files, without fitting any parameters."""
from baseR import *
from collections import defaultdict
from functools import lru_cache
def finished(key):return read(path(key)/'done.json',{})
@lru_cache(None)
def cells(key,file='metrics.csv'):
    f=path(key)/file
    return rows(f) if finished(key) and f.exists() else []
def pct(seq):
    return '—' if not seq else f'{100*st.mean(seq):.2f}%'
def write_report(final):
    cells.cache_clear()
    paired=[];text=[];add=text.append
    def pair(section,condition,order,dep,m,a,b):
        if len(a)!=3 or len(b)!=3:return
        x=summary([100*(v-w) for v,w in zip(a,b)])
        delta=x['mean']
        z=dict(section=section,condition=condition,order=order,depth=dep,metric=m,
               method=st.mean(a),base=st.mean(b),delta_pp=delta,sd_pp=x['sd'],low95=x['low'],high95=x['high'],
               passed=delta>=5 and x['low']>0,**{f'delta_{s}':100*(v-w) for s,v,w in zip(SEEDS,a,b)})
        paired.append(z)
        return z
    def stats(x):
        if not x:return 'недостаточно пар'
        return f"{100*x['method']:.2f}% против {100*x['base']:.2f}%, {x['delta_pp']:+.2f} п. п., 95% ДИ [{x['low95']:.2f}, {x['high95']:.2f}], SD {x['sd_pp']:.2f}"
    def verdict(ok):
        return 'нет полной проверки' if ok is None else 'подтверждено' if ok else 'не подтверждено'
    def collect(keys,filter_,metric):
        a=[]
        for key in keys:
            v=[float(t[metric])for t in cells(key)if filter_(t)]
            if len(v)==1:a.append(v[0])
        return a
    def vt(prefix,mode,dep,o='direct',metric='acc',r=None):
        def match(v):
            return v['order']==o and int(v['depth'])==dep and v['split']!='e_train' and v['mode']==mode and (r is None or int(v['r'])==r)
        return collect([prefix+str(s) for s in SEEDS],match,metric)
    def hv(prefix,split,selected,depths,edge,metric='hit',order='direct'):
        vals=[]
        for s in SEEDS:
            z=[float(t[metric])for t in cells(prefix+str(s),'heads.csv') if t['order']==order and t['split']==split and t['edge']==edge and int(t['depth'])in depths and [int(t['layer']),int(t['head'])] in selected]
            if z:vals.append(st.mean(z))
        return vals
    stamp=now()[:10].replace('-','')
    add('# Биномиальный перенос по правым связям · '+('итоги' if final else 'ход серии'))
    add('Валидация. Закрытый тест не открывался. Для пар используем seed 11, 22, 33. SD показывает разброс разностей по seed. Критерий выигрыша — от +5 п. п. при положительной нижней границе парного t-интервала 95%. Отдельные строки не корректировались за множественные проверки.')
    add('## 1. Карта голов и перенос без обучения')
    h=read(RUN/'heads.json',{});chosen=read(RUN/'selection.json',{})
    add(f"Выбор по R-c на обучающих графах — {h.get('selected','—')}. Выбор на D12 — {chosen.get('best','—')}.")
    if h.get('complete'):
        add(f"Лучшая голова R-c {h['hit']:.2%}. P1.1, верхняя граница 30% — "+verdict(h['hit']<=.3)+'.')
    reportheads=[]
    for arm,prefix,split in [('LoRA','1_map_','train')]+[(a,'2_eval_'+a+'_','e_train')for a in ['E0','E1','E2','E2-fix']]:
        for o in ('direct','shuffle'):
            for tag,ds in [(split,range(1,9)),('valid',[12]),('valid',[16]),('valid',[32])]:
                entry=dict(arm=arm,order=o,subset=tag,depth=str(list(ds)))
                for e in ('R_q','R_c','L_q','L_c'):
                    for m in ('hit','mass','entropy','sink'):
                        vs=hv(prefix,tag,h.get('supervise',FIXED),ds,e,m,o)
                        if len(vs)==3:entry[e+'_'+m]=st.mean(vs)
                if 'R_q_hit'in entry:reportheads.append(entry)
    if reportheads:
        table(RUN/'head_summary.csv',reportheads)
        add('Средние по выбранной для обучения паре голов. Полная карта всех 48 голов хранится в heads.csv каждого запуска.')
        add('| Ветка | Порядок | Графы | Глубина | R-q | R-c | Масса R-c |\n|---|---|---|---|---:|---:|---:|\n'+'\n'.join(f"| {v['arm']} | {v['order']} | {v['subset']} | {v['depth']} | {v['R_q_hit']:.2%} | {v['R_c_hit']:.2%} | {v['R_c_mass']:.3f} |"for v in reportheads))
    control='1_controls_'
    for o in ('direct','shuffle'):
        for dep in (16,32):
            for m in ('acc','all4'):
                b=vt(control,'plain',dep,o,m)
                for mode in ('selected','raw','top1','left','right','wrong'):
                    for r in ([None]if mode=='selected'else [16,64,96]):
                        x=pair(1,mode+' '+str(r or ''),o,dep,m,vt(control,mode,dep,o,m,r),b)
                        if m=='acc' and mode=='selected':add(f'{o} D{dep}, перенос против LoRA — '+stats(x)+'.')
    if h.get('hit',0)>=.9 and chosen.get('best'):
        tag='selected' if chosen['best'][0]=='one' else 'best_one'
        z=pair(1,'single head','direct',32,'acc',vt(control,tag,32),vt(control,'plain',32))
        add('P1.1. Лучшая одиночная голова на D32 — '+stats(z)+'. Условие +20 п. п. — '+verdict(z['delta_pp']>=20 if z else None)+'.')
    oracle=[v for r in (64,96)for v in vt(control,'right',32,r=r)]
    wrong=[v for r in (64,96)for v in vt(control,'wrong',32,r=r)]
    weak=[v for dep in (16,32)for v in vt(control,'right',dep,r=16)]
    add('P1.2. Правый Oracle на D32 — '+pct(oracle)+', условие ≥80% в каждом запуске — '+verdict(min(oracle)>=.8 if len(oracle)==6 else None)+'. Перемешанные связи — '+pct(wrong)+'. P1.3. Oracle при r=16 — '+pct(weak)+' при случайном уровне 25%.')
    add('## 2. Связи после обучения на коротких цепочках')
    add('Обычное продолжение LoRA сопоставлено с разметкой R-q и R-c и с добавлением переноса. Истинные рёбра в оценку этих вариантов не подаются. Адаптеры сравниваются при одинаковом потоке примеров.')
    arms=read(RUN/'matching.json',{});add('Проверка совпадения начальных весов и примеров — '+verdict(arms.get('paired'))+'.')
    for arm in arms.get('arms',[]):
        e='2_eval_'+arm+'_';pick=read(RUN/f'choice_{arm}.json',{}).get('r')
        tr=hv(e,'e_train',h.get('supervise',FIXED),range(1,9),'R_c')
        va=hv(e,'valid',h.get('supervise',FIXED),[16,32],'R_c')
        p=[finished(e+str(s))for s in SEEDS]
        drift=[x['ppl']/x['before']-1 for x in p if x.get('before')]
        add(f'{arm}. R-c на обучающих графах {pct(tr)}, на прямых D16/32 {pct(va)}. P2.1 — '+verdict(st.mean(tr)>=.95 and st.mean(va)>=.9 if arm!='E0' and len(va)==len(tr)==3 else None)+'. Среднее изменение перплексии '+pct(drift)+'. P2.4, не более 2% — '+verdict(max(drift)<=.02 if len(drift)==3 else None)+'.')
        if arm=='E0':continue
        for mode,r in [('plain',None),('raw',pick)]:
            for dep in DEPTHS:
                for o in ('direct','shuffle'):
                    for m in ('acc','all4'):
                        a=vt(e,mode,dep,o,m,r);b=vt('2_eval_E0_','plain',dep,o,m)
                        x=pair(2,arm+' '+mode,o,dep,m,a,b)
                        if m=='acc' and dep in (16,32) and x:
                            add(f'{arm} {mode}, {o}, D{dep} против E0 — '+stats(x)+'.')
                            if dep==32 and o=='direct' and mode=='raw':
                                add('P2.2, прирост от 20 п. п. при hit ≥98% — '+verdict(x['delta_pp']>=20 if len(va)==3 and st.mean(va)>=.98 else None)+'.')
                            if o=='direct' and mode=='plain' and arm=='E1':add('P2.3. Сравнение без переноса приведено выше. Малое различие само по себе не доказывает эквивалентность.')
    add('## 3. Малые модели')
    for typ in ['ar','short']:
        a=[read(f)['minimum']for f in RUN.glob('20261226_3_'+typ+'*/done.json')if 'minimum'in read(f)]
        add(f'{typ}, завершено {len(a)} из 24, минимум среди проверок {pct([min(a)] if a else [])}.')
    audit=finished('3_audit')
    if audit:add('Аудит загрузки, каузальности, считывания ответа, функции потерь и сопоставление с Maze пройдены. Причина низкой точности не установлена.')
    for model in ['V0','B-lin','L']:
        keys=[f'3_masked_{model}_{s}'for s in SEEDS]
        data=[cells(k)for k in keys]
        if not all(data):continue
        grid=defaultdict(list)
        for group in data:
            for z in group:
                if int(z['depth'])==12 and z['order']=='direct':grid[z['r'],z['loops']].append(float(z['acc']))
        choice=max(grid,key=lambda k:st.mean(grid[k]))
        frozen('mask_'+model,list(choice))
        keys=[f'3_val_{model}_{s}'for s in SEEDS]
        for dep in (16,32):
            for o in ('direct','shuffle'):
                cond=lambda z:z['order']==o and int(z['depth'])==dep
                a=collect(keys,lambda z:cond(z) and (z['r'],z['loops'])==choice,'acc')
                b=collect([f'3_val_V0_{s}' for s in SEEDS],cond,'acc')
                if model!='V0':pair(3,model,o,dep,'acc',a,b)
                add(f'Маска правого маршрута, {model}, r и L {choice}, {o} D{dep} — {pct(a)}.'+(' P3.3, от 80% — '+verdict(st.mean(a)>=.8)+'.' if model=='B-lin' and o=='direct' and a else ''))
    add('Маска раскрывает граф. По ней нельзя судить о самостоятельном поиске связей. Время looped и B-lin на VT нужно сопоставлять по измерениям.')
    add('## 4. Maze и затраты')
    legacy=[]
    for mask in ('masked','free'):
        for method,r in [('V0',1),('B-lin',16)]:
            keys=[f'4_reuse_{mask}_{method}_{s}'for s in SEEDS]
            for split in ('dev8_orig_0','dev8_novel_0','dev8_orig_1','dev12_orig_0'):
                for group in (['all','known','novel'] if split=='dev12_orig_0' else ['all']):
                    e=dict(mask=mask,method=method,split=split,group=group)
                    for metric in ('exact','precision','recall','f1','extra'):
                        v=collect(keys,lambda z:z['condition']==f'{split}_r{r}'and z['group']==group,metric)
                        if len(v)==3:e[metric]=st.mean(v)
                    if 'exact'in e:legacy.append(e)
    if legacy:
        table(RUN/'maze_saved.csv',legacy)
        add('Прежние веса. Переименование, заполнение и обобщение по размеру рассматриваются отдельно.')
        add('| Маска | Метод | Вход | Концы | Точный путь | Точность | Полнота | F1 | Лишние клетки |\n|---|---|---|---|---:|---:|---:|---:|---:|\n'+'\n'.join(f"| {v['mask']} | {v['method']} | {v['split']} | {v['group']} | {v['exact']:.2%} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['extra']:.2f} |"for v in legacy))
    speed=finished('4_speed');gate=read(RUN/'maze_gate.json',{})
    add('Доля точных коротких путей до четырёх рёбер по seed — '+str(gate.get('short4','—'))+'. Порог V0 — '+verdict(gate.get('passed'))+'.')
    if speed:add(f"Отношение FLOPs V0+ к B-lin {speed['relative_flops']:.3f}. L={speed['loops']}, отношение медиан времени к B-lin {speed['relative_time']:.3f}. Между целыми числами повторов сохраняется разница.")
    add('16×16 требует 256 уникальных имён. На этом размере 112 имён отсутствовали при обучении. Это отдельная проверка с изменением словаря.')
    for split in ('dev8','val12','val16'):
        for group in ('all','long','short'):
            for m in ('exact','f1'):
                def maze(method,r,mask='masked'):
                    return collect([f'4_fit_{mask}_{method}_{s}' for s in SEEDS],
                        lambda v:v['split']==split and v['group']==group and int(v['r'])==r,m)
                b=maze('B-lin',16)
                for method in ('V0','V0+','L'):
                    stat=pair(4,'B-lin16 vs '+method,split,group,m,b,maze(method,1))
                    if stat and group=='long' and m=='exact':
                        add(f'{split}, длинные пути, B-lin против {method} — '+stats(stat)+'.')
                        if split=='dev8' and method=='V0+':add('P4.1, от +20 п. п. — '+verdict(stat['delta_pp']>=20 if gate.get('passed') else None)+'.')
                for r in (32,64):pair(4,f'r{r} vs r16',split,group,m,maze('B-lin',r),b)
                if group=='all' and m=='exact' and len(b)==3:
                    vals=[maze('B-lin',r)for r in (16,32,64)]
                    add(f'{split}, P4.2, r=16/32/64 — '+', '.join(map(pct,vals))+'.')
                    for mask in ('random','free'):
                        add(f'P4.3, один seed, {mask}, B-lin и V0 — {pct(maze("B-lin",16,mask))} и {pct(maze("V0",1,mask))}.')
    add('## 5. Автомат B-kron')
    for caus in (1,0):
        for o in ('direct','shuffle'):
            for dep in (16,32):
                for comp in ('mix','left' if caus else 'open'):
                    key=f'5_eval_{caus}_'
                    stat=pair(5,'kron vs '+comp,o,dep,'acc',vt(key,'kron',dep,o),vt(key,comp,dep,o))
                    if stat:add(f'P5, причинность {caus}, {o} D{dep}, автомат против {comp} — '+stats(stat)+'.')
    add('Все сравнения B-kron диагностические. Оба отношения заданы явно. Матрицы переходов τ записаны в done.json каждой ветви.')
    timing=[]
    for f in sorted(RUN.glob('20261226_*/done.json')):
        v=read(f)
        if v.get('median_s'):
            timing.append(dict(run=f.parent.name,median_ms=v['median_s']*1000,steps=v['steps'],seconds=v['seconds']))
    if timing:table(RUN/'speed.csv',timing)
    add('## Ограничения и пропуски')
    for f in sorted((RUN/'skipped').glob('*.json')):add('- '+f.stem+' — '+read(f)['reason'])
    add('Полные условия и метрики записаны в CSV внутри каждого задания. Неполные тройки исключены из парных сравнений. Для выводов учитывайте все отступления из DEVIATIONS.md.')
    if paired:table(RUN/'paired.csv',paired)
    target=HOME/('REPORT_'+stamp+'_RU.md' if final else 'PROGRESS.md')
    tmp=target.with_suffix('.partial');tmp.write_text('\n\n'.join(text)+'\n');tmp.replace(target)
