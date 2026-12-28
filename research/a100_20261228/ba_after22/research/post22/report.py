"""Called only at end of queue. Dry checks use build() in memory."""
from base import *
from collections import defaultdict
def path(name):return ROOT/('20261222_'+name)
def stats(name):return read(path(name)/'done.json',{})
def csvrows(name,file='metrics.csv'):
    p=path(name)/file
    return list(csv.DictReader(p.open())) if p.is_file() else []
def mean(z):
    a=list(z)
    return statistics.mean(a) if a else None
def pct(v):return '—' if v is None else f'{100*float(v):.2f}%'
def grid(name,filters,metric='acc',file='metrics.csv'):
    return {(int(r['depth']),r['order']):float(r[metric]) for r in csvrows(name,file) if all(str(v)==r.get(k) for k,v in filters.items())}
def build():
    lines=['# Проверка биномиального переноса после 22 декабря','',f'Срез на {now()} МСК. Только обучение и валидация. Закрытый тест не читали. Во всех таблицах прямой и перемешанный порядки разделены. Контрольный повтор старой LoRA дал разброс 0 п. п. Один повтор не оценивает вариативность между seed.','','## A. Качество связей и точность','', '| Модель | Порядок | D1–8 | D12 | D16 | D32 | Все четыре на D32 |','|---|---|---|---|---|---|---|']
    pairs=[]
    def comparison(tag,control,method):
        for key in sorted(set.intersection(*(set(u)&set(v) for u,v in zip(control,method)))) if control and len(control)==len(method) else []:
            x=[100*(v[key]-u[key]) for u,v in zip(control,method)];n=len(x)
            delta=mean(x);t={3:4.302653,4:3.182446,5:2.776445}.get(n)
            w=t*statistics.stdev(x)/math.sqrt(n) if t else None
            pairs.append(dict(contrast=tag,depth=key[0],order=key[1],n=n,delta_pp=delta,lower95=delta-w if t else None,upper95=delta+w if t else None,noise_pp=0.,per_seed=x))
    for name in ['A4_frozen','A4_pilot','A4_new','C_train','D_train_22','D_train_33']:
        if not stats(name):continue
        a=grid(name,{});b=grid(name,{},'all4')
        for o in ['direct','shuffle']:
            lines.append('| '+' | '.join([name,o,pct(mean(a[d,o] for d in range(1,9)))]+[pct(a[d,o]) for d in (12,16,32)]+[pct(b[32,o])])+' |')
    lines+=['','В q измеряется ссылка на определение. В c измеряется ссылка из одного определения на другое. Позиция цвета для v лежит в будущем. При маске пустая строка остаётся на месте. В старой схеме ориентиром была правая часть присваивания.']
    for name in ('A4_new','A4_pilot','A4_frozen'):
        info=stats(name)
        if info:
            s,i,h=info['top'][0]
            lines.append(f"\n{name}. На прямых D1–8 лучшее s(q) у L{i} H{h} равно {pct(s)}.")
    a=stats('A1_new');s=stats('A2_new');learn=stats('A3_new')
    if a:
        o=a['oracle']['d32'];m=a['causal']
        lines+=['',f"PA1. На прямых D32 Oracle дал {pct(o)}. Порог 90% "+('пройден.' if o>=.9 else 'не пройден.')+f" Причинный Oracle в перестановках на D8, D16 и D32 дал {pct(m['shuffle8'])}, {pct(m['shuffle16'])}, {pct(m['shuffle32'])}."]
    lines+=['','### A2. Масса и точность в зависимости от качества связей','','| D | s | Прогноз s^D | Масса на цвете | Точность |','|---|---|---|---|---|']
    for v in csvrows('A2_new','noise_curve.csv'):
        lines.append('| '+' | '.join([v['depth'],v['s'],pct(v['forecast']),pct(v['mass']),pct(v['accuracy'])])+' |')
    if s:
        val=s.get('sstar')
        lines+=['',f"PA2. Порог s* на сетке для D16 составляет {val}." if val is not None else 'PA2. Порог 90% на D16 не достигнут ни в одной точке.']
    if learn:
        lines+=['',f"PA3. По D12 выбрано {learn['best']}. Точность {pct(learn['d12'])}. Максимум L11 H1 составил {pct(learn['one'])}."]
    lines+=['','## A5 и C. Глубина и слои полного внимания','']
    for o in ('direct','shuffle'):
        probe=csvrows('A5',o+'.csv')
        if probe:
            lines+=['',o,'','| k | Слой наибольшего прироста | Ожидался |','|---|---|---|']
            for k in range(1,9):
                seq=[float(z['k'+str(k)]) for z in probe]
                best=max(range(1,24),key=lambda j:seq[j]-seq[j-1])
                lines.append(f"| {k} | {best} | {4*k-1 if k<=6 else '—'} |")
        c,b=grid('C_train',{}),grid('A4_new',{})
        if c and b:
            gap=100*mean(c[d,o]-b[d,o] for d in (7,8,12))
            lines+=['',f'PC1, {o}. Средняя разность 1.7B и 2B на D7, D8 и D12 составляет {gap:+.2f} п. п. Сравниваем один seed. Различия предобучения не позволяют приписать эффект только числу слоёв.']
    lines+=['','## B. Проверка малых моделей','','Проверены идентификаторы заполнителя и цветов, положение считывания, декодирование графа и маски. Подтверждённого сдвига метки нет. При провале обобщения на коротких входах заполнение не может быть единственной причиной.']
    for p in sorted(ROOT.glob('20261222_B*/done.json')):
        v=read(p)
        if 'train' in v:lines.append(f"\n* {p.parent.name[9:]} · обучение {pct(v['train'])}, прямой {pct(v['direct'])}, перемешанный {pct(v['shuffle'])}, порог {'пройден' if v['passed'] else 'не пройден'}.")
    lines+=['','## D и E. Повторы и резкость внимания','']
    control=['A4_new','D_train_22','D_train_33']
    for metric in ['acc','all4']:
        f={'condition':None}
        if learn:
            op=learn['best'];f={k:op[k] for k in ('group','r','top','alpha','sink')}
            comparison('D A3 '+metric,[grid(n,{},metric) for n in control],[grid(n,f,metric,'grid.csv') for n in ('A3_new','D3_22','D3_33')])
    for method in ['E1','E2','E3']:
        for r in [1,8,16,32,64]:
            comparison(f'{method} r{r} vs E0',[grid('E0_'+str(i),{'r':1}) for i in (11,22,33)],[grid(method+'_'+str(i),{'r':r}) for i in (11,22,33)])
    for p in sorted(ROOT.glob('20261222_E*/ppl.csv')):
        v=list(csv.DictReader(p.open()));mx=max(float(r['change']) for r in v)
        lines.append(f"\n{p.parent.name}. PE3, максимальное изменение перплексии {mx:+.2f}%.")
    lines+=['','## F. Перенос и петля','']
    for m in ['L','B-lin','B-MLP','extra','V0+']:
        comparison('F1 '+m,[grid(f'F1_V0_{i}',{},file='selected.csv') for i in (11,22,33)],[grid(f'F1_{m}_{i}',{},file='selected.csv') for i in (11,22,33)])
    def f2(m,i,family):return {(int(v['k']),v['order']):float(v['pair']) for v in csvrows(f'F2_{m}_{i}') if v['pair'] and v['family']==family}
    for family in ['word','alternating','suffix']:
        for m in ['L','B-lin','B-MLP','ov-own','ov-lr','ov-ladder','kron8','kron32','step','Lm2','Lm4','extra-lr','V0+']:
            comparison('F2 '+family+' '+m,[f2('V0',i,family) for i in (11,22,33)],[f2(m,i,family) for i in (11,22,33)])
    lines+=['','### Парные разности','', 'В таблице приведены средние в п. п. и описательные 95% t-интервалы по парным seed. В CSV сохранены индивидуальные разности и остальные глубины.','','| Сравнение | Глубина | Порядок | Разность | 95% ДИ |','|---|---|---|---|---|']
    for v in pairs:
        if v['depth'] in (16,32) and v['n']==3:lines.append(f"| {v['contrast']} | {v['depth']} | {v['order']} | {v['delta_pp']:+.2f} | [{v['lower95']:+.2f}, {v['upper95']:+.2f}] |")
    if not pairs:lines.append('\nЗавершённых троек для сравнения нет.')
    lines+=['','## G. Перенос между размерами Maze','']
    for p in sorted(ROOT.glob('20261222_G*/done.json')):
        z=read(p);lines.append(f"\n* {p.parent.name} · 8×8 {pct(z['exact8'])}, 12×12 {pct(z['exact12'])}, короткие пути {pct(z['short8'])}.")
    lines+=['','## Условия и пропуски','']
    for p in sorted(Path('.').glob('decision*.json')):lines.append('* '+p.stem+' · '+read(p)['note'])
    for p in sorted(ROOT.glob('*/failed.json')):lines.append('* '+p.parent.name+' · '+read(p)['reason'])
    for s in ('A1','A2','A3','A4','A5','B','C','D','E','F1','F2','G'):
        if not list(ROOT.glob('20261222_'+s+'*/done.json')):lines.append('* '+s+' · нет завершённых запусков. Причины и последнее выполненное задание см. в events.log.')
    lines+=['','Приведены валидационные результаты. До завершения трёх сопоставимых запусков разности рассматриваем как диагностические. Не делаем вывода об успехе переноса на закрытом тесте.']
    return '\n'.join(lines)+'\n',pairs
if __name__=='__main__':
    text,pairs=build()
    if pairs:table(ROOT/'paired.csv',pairs)
    Path('REPORT_20261222_RU.md').write_text(text)
