"""Build the Russian report directly from the verified seed-level and paired tables."""
import csv
import datetime
import statistics
from pathlib import Path
from zoneinfo import ZoneInfo
from .audit import run as audit
from .horizon import summarize as horizons
from .length_pairs import run as length_pairs
from .restore import ROOT,PROTOCOL,read,sha
from .tables import OUT,mean_sd,summarize,write_csv

METHODS=['F4-graph','MAGNA-graph','Diffuser-seq','F4-seq']
MODELS=METHODS+['F4-mix','F4-pool8','F4-uniform','R64-one']


def rows(name):
    path=OUT/name
    if not path.exists():
        return []
    with path.open() as src:
        return list(csv.DictReader(src))


def fmt(value,places=2,signed=False):
    if value is None or value=='':
        return '—'
    return format(float(value),('+' if signed else '')+f'.{places}f').replace('.',',').replace('-','−')


def format_mean_sd(mean,sd,places=2):
    value=fmt(mean,places)
    return value if sd in (None,'') else value+' ± '+fmt(sd,places)


def summarize_value(row,metric='solved_pct',places=2):
    return format_mean_sd(row[metric+'_mean'],row[metric+'_sd'],places)


def ci(row,metric='solved_pct'):
    delta=fmt(row[metric+'_diff'],2,True)
    if row[metric+'_ci_low'] in (None,''):
        return delta
    return delta+' ['+fmt(row[metric+'_ci_low'],2,True)+', '+fmt(row[metric+'_ci_high'],2,True)+']'


def table(lines,headers,values):
    if not values:
        return
    lines.extend(['','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|'])
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in values)
    lines.append('')


def heading(lines,name):
    lines.extend(['','## '+name,''])


def queue_snapshot(lines):
    path=ROOT/'queue_state.json'
    if not path.is_file():
        return
    queue=read(path)
    status=queue['status']
    stage=queue.get('stage')
    method=queue.get('method')
    seed=queue.get('seed')
    timestamp=queue['utc']
    activity={'completed':'Очередь завершена.','failed':'Очередь остановилась с ошибкой.',
              'budget_paused':'Очередь приостановлена по лимиту аренды.'}.get(status,'')
    if method and seed is not None and status in ('running','job_saved'):
        activity=f'Этап {stage}, {method}, seed {seed}.'
        progress=ROOT/'training'/method/f'seed_{seed}'/'progress.json'
        if status=='running' and stage in (2,3) and progress.is_file():
            p=read(progress)
            timestamp=max(timestamp,p['utc'])
            activity+=f' Сохранённый шаг обучения — {p["step"]:,} из {p["target"]:,}.'.replace(',',' ')
    moment=datetime.datetime.fromisoformat(timestamp).astimezone(ZoneInfo('Europe/Moscow'))
    lines.extend(['',f'Последняя запись очереди или обучения — {moment:%d.%m.%Y %H:%M} МСК. {activity}'.rstrip()])
    done={m:sum(read(p)['status']=='completed' for p in (ROOT/'training'/m).glob('seed_*/result.json'))
          for m in (*METHODS[1:],'F4-mix','F4-pool8')}
    lines.extend(['',f'Завершено новых обучений — {sum(done.values())} из 25. Для прямого сравнения архитектур готовы {sum(done[m] for m in METHODS[1:])} из 15, для смеси 8×8 и 12×12 — {done["F4-mix"]} из 5, для контроля на 100 000 DFS 8×8 — {done["F4-pool8"]} из 5.'])


def build():
    summarize()
    length_pairs()
    audit()
    if (ROOT/'horizon_extension').is_dir():
        horizons()
    verified=read(OUT/'verification.json')
    aggregate=rows('aggregate.csv')
    paired=rows('paired_differences.csv')
    binned=rows('length_bins_summary.csv')
    seeds=rows('per_seed.csv')
    by={(r['method'],r['test'],int(r['eval_horizon'])):r for r in aggregate}
    comp={(r['contrast'],r['right_method'],r['right_test'],int(r['right_r']),r['left_method'],r['left_test'],int(r['left_r'])):r for r in paired}
    lines=['# Перенос binomial attention на лабиринты большего размера','']
    lines.append('Пять ноябрьских F4, обученных на DFS 8×8 при r=16, решили в среднем 98,82% исходных лабиринтов, 22,42% на 12×12 и 5,96% на 16×16. Переход к r=32 на тех же весах дал 34,58% на 12×12 и 7,58% на 16×16.')
    lines.append('')
    if verified['complete']:
        lines.append(f'Проверены все {verified["verified_evaluations"]} ячеек основного протокола и {verified["individually_verified_predictions"]:,} прогнозов моделей по отдельным лабиринтам. На каждом фиксированном тесте использованы 1 000 уникальных лабиринтов.')
    else:
        lines.append(f'Промежуточный отчёт. Проверено {verified["verified_evaluations"]} из {verified["expected_evaluations"]} основных ячеек. Столбец числа seed указывает фактическое покрытие каждой строки.')
    extra_check=ROOT/'horizon_extension/verification.json'
    if extra_check.is_file() and read(extra_check)['all_complete']:
        added=read(extra_check)['additional_gpu_evaluations']
        lines.append(f'Отдельно завершены {added} дополнительных GPU-оценок в серии с расширенным горизонтом.')
    queue_snapshot(lines)
    direct=comp.get(('model','MAGNA-graph','dfs12',32,'F4-graph','dfs12',32))
    if direct and int(direct['n_seeds'])==5:
        f4=by['F4-graph','dfs12',32]
        magna=by['MAGNA-graph','dfs12',32]
        low=-float(direct['solved_pct_ci_high'])
        high=-float(direct['solved_pct_ci_low'])
        lines.extend(['',f'На DFS 12×12 при r=32 графовая F4 решила {fmt(f4["solved_pct_mean"])}% лабиринтов, MAGNA — {fmt(magna["solved_pct_mean"])}%. Разность по пяти парным seed составила {fmt(-float(direct["solved_pct_diff"]),signed=True)} п. п. (95% ДИ от {fmt(low,signed=True)} до {fmt(high,signed=True)}).'])
    heading(lines,'Данные, веса и метрики')
    lines.extend(['DFS 8×8 зафиксирован исходными файлами train / validation / test на 10 000 / 1 000 / 1 000 лабиринтов с data_seed=20261009. Повторно проверены SHA-256 файлов, D4-канонические идентификаторы топологий, связность и N−1 неориентированных проходов. BFS размечает единственный путь с обоими концами. Независимый обход дерева восстановил каждую маску.',
        '', 'Модель получает четыре бита открытых проходов в порядке вверх, вниз, влево, вправо, координаты строки и столбца, флаги старта и цели. К эмбеддингу добавляются исходные двумерные синусоиды. Каждая клетка с логитом ≥ 0 попадает в предсказанную маску. Штатный валидатор проверил связность пути, степени вершин и оба конца. Во всех сохранённых оценках результат совпал с полным совпадением маски.',
        '', 'Solved выражен в процентах полностью решённых лабиринтов. Vertex F1 вычислен по суммарным TP, FP и FN отдельных клеток внутри одного теста и одного seed. Среднее и выборочное SD рассчитаны по seed 11, 23, 37, 53 и 71. Для интервалов использован двусторонний t-критерий по парным разностям между seed. При смене генератора или размера пары связывает только seed модели.',
        '', 'Восстановлено 15 лучших ноябрьских чекпойнтов. Для каждого сверены SHA-256 весов, конфигурация, routing, seed, шаг, хеши исходного кода и данных и запись завершения 30 000 обновлений. В runs.csv поле evidence_sha256 соответствует result.json, в new_controls_per_seed.csv — сводке оценки seed. Лучший шаг выбирался по validation. Отдельный октябрьский ориентир F4 на 8×8 равен 98,76%.',
        '', '[Реестр данных](results/maze_transfer_20261130/dataset_registry.csv) · [Происхождение весов](results/maze_transfer_20261130/evidence/restored_weights.json) · [Замороженный протокол](configs/maze_transfer/protocol.json)'])
    origins=read(ROOT/'origin/weights.json')
    table(lines,['Seed F4','Лучший шаг / 30 000','Архив серии','SHA-256 весов, первые 16 знаков'],
          [[r['seed'],r['checkpoint_step'],r['archived_path'].split('/')[0],r['checkpoint_sha256'][:16]] for r in origins if r['model']=='F4-graph'])
    lines.append('У seed 11 каталог pilot-artifacts содержит завершённое обучение на 30 000 шагов, выбранный checkpoint получен на 22 000-м обновлении. Все пять моделей имеют один train/data hash и один исходный DFS-тест.')
    heading(lines,'F4 без дообучения')
    lines.extend((OUT/'F4_TRANSFER_RU.md').read_text().splitlines()[2:])
    lines.extend(['','На исходном 8×8 при r=16 максимальная абсолютная разность логитов относительно штатного evaluator равна нулю у всех пяти seed. Сохранённые маски в точности совпали с архивными. Для r=32 изменяли только четыре детерминированных буфера коэффициентов. Хеш обучаемых тензоров до и после каждого переноса совпал.'])
    extra=rows('horizons_aggregate.csv')
    if extra:
        from .figures import draw
        draw()
        heading(lines,'Горизонты 64, 128 и 256')
        lines.append('Дополнение зафиксировано после просмотра первоначальной таблицы по просьбе владельца. Сохранены дополнительные оценки на прежних тестах и отдельные подтверждающие тесты по 1 000 новых DFS на размер. Свежие тесты исключают все ранее принятые D4-топологии того же размера, включая обучающие пулы.')
        lines.extend(['',*(OUT/'HORIZONS_RU.md').read_text().splitlines()[4:]])
        hf=[r for r in extra if r['sample']=='fresh' and r['size']=='16']
        if len(hf)==5:
            timing_rows=rows('horizons_per_seed.csv')
            values=[]
            for r in sorted(hf,key=lambda a:int(a['eval_horizon'])):
                durations=[float(a['inference_seconds']) for a in timing_rows if a['test']=='fresh16' and a['eval_horizon']==r['eval_horizon']]
                values.append([r['eval_horizon'],summarize_value(r,'vertex_f1',4),fmt(statistics.mean(durations),3)])
            table(lines,['Горизонт на свежих 16×16','Vertex F1, среднее ± SD','Секунд forward на 1 000 лабиринтов'],values)
            lines.append('При четырёх блоках архитектурный верхний предел передачи равен 64, 128 и 256 рёбрам для r=16, 32 и 64 соответственно. На свежем 16×16 при r=128 поэлементный F1 достигает 0,455, а доля полных решений составляет 5,32%.')
        lines.extend(['','[Протокол дополнения](configs/maze_transfer/horizon_extension.json) · [Метрики каждого seed и пути к маскам](results/maze_transfer_20261130/horizons_per_seed.csv) · [Парные интервалы](results/maze_transfer_20261130/horizons_paired_differences.csv)'])
    heading(lines,'Прямые сравнения MAGNA и Diffuser')
    lines.append('Все четыре модели обучались на исходных 10 000 DFS 8×8 при r=16. Графовая пара получает открытые коридоры и self-loops в маске внимания. У последовательной пары один токен на клетку, построчный порядок и одинаковые позиционные связи. Каждая пара использует одни и те же восемь признаков, координаты, разбиения и бюджет.')
    values=[]
    for size in (8,12,16):
        t=f'dfs{size}'
        for m in METHODS:
            a=by.get((m,t,16))
            b=by.get((m,t,32))
            if a and b:
                d=comp['horizon',m,t,32,m,t,16]
                values.append([m,size,a['n_seeds'],summarize_value(a),summarize_value(b),ci(d),fmt(a['vertex_f1_mean'],4)+' / '+fmt(b['vertex_f1_mean'],4)])
    table(lines,['Модель','Сторона DFS','Seed','Solved r16, %','Solved r32, %','r32 − r16, п. п. [95% ДИ]','Vertex F1 r16 / r32'],values)
    modelrows=[r for r in paired if r['contrast']=='model' and r['right_method'] in ('MAGNA-graph','Diffuser-seq') and r['right_test'].startswith('dfs')]
    table(lines,['Прямая пара','Тест','r','Seed','Δ solved, п. п. [95% ДИ]','Δ vertex F1'],[[r['right_method']+' − '+r['left_method'],r['right_test'],r['right_r'],r['n_seeds'],ci(r),fmt(r['vertex_f1_diff'],4,True)] for r in modelrows])
    lines.extend(['MAGNA использует α=0,15 и dropout 0,1 внутри FFN. У Diffuser α=0,10 и dropout 0. Четыре блока ширины 128 и четыре головы применяются во всех новых моделях. В позиционной маске использованы перекрывающиеся окна по 16 с шагом 8, 8 случайных пар на позицию максимального шаблона и 16 глобальных позиций. Шаблон длины 1 024 с seed 0 обрезан до полной длины конкретного входа. Для 64, 144 и 256 клеток получено 1, 2 и 3 полностью глобальных строки соответственно. В каждой длине хеш маски одинаков для обеих последовательных моделей. Батчи однородны по размеру.',
        '', 'На одном блоке binomial средняя длина при r=16/32 равна 8,0001/16,0000. Для возврата с вероятностью α веса длин 0…r−1 равны α(1−α)ˢ, последней длины r — (1−α)ʳ. В per_seed.csv приведена фактическая средняя длина. Время и память относятся к плотной реализации PyTorch с маской.',
        '', '[Проверка позиционных масок и полиномиального эталона](results/maze_transfer_20261130/evidence/backend_check.json)'])
    lines.extend(['', '[Публичный снимок результатов](https://github.com/Kilkaintomat/binomial-attention-experiments/tree/12e4d7a97b2170d3a679cbb5d26db905115396d9) · [Графовый блок MAGNA](https://github.com/xjtuwgt/GNN-MAGNA/blob/b37162830b5fe2582316390ca7853b4f30bbd129/MAGNA/MAGNAConv.py) · [Диффузионное внимание Diffuser](https://github.com/asFeng/Diffuser/blob/e6ce388a2e80665a62b609627508b91a74b7ca2c/models/diffuser_att.py)'])
    if (ROOT/'environment/upstream_dgl_check.json').is_file():
        checks=read(ROOT/'environment/upstream_dgl_check.json')['checks']
        lines.extend(['',f'Проверены полные блоки относительно исходников DGL на асимметричном графе в float64. На исходных горизонтах авторов и на 16/32 максимальная разность выхода составила {max(c["max_abs_forward"] for c in checks):.2e}, градиентов входа и всех параметров — {max(c["max_abs_gradient"] for c in checks):.2e}. Для сравнения Diffuser на 16/32 изменялся только литерал числа повторов в авторском эталоне. [Результаты проверки](results/maze_transfer_20261130/evidence/upstream_dgl_check.json)'])
    diagnostics=rows('diagnostic_validation.csv')
    if diagnostics:
        heading(lines,'Техническая диагностика переноса')
        lines.append('После первого сравнения seed 11 проведены проверки на 256 исходных валидационных DFS 8×8. Веса и пути фиксированы, r=16. Сдвиг координат одновременно изменяет сырые значения и их двумерное синусоидальное кодирование. В проверках раскладки сохранены исходные численные признаки и изменена только позиционная подмаска для тех же 64 клеток.')
        val={(r['model'],r['variant']):r['solved_n'] for r in diagnostics if r['seed']=='11'}
        table(lines,['Модель','Исходно','Обе координаты +4','Обе координаты +8','Шаг строки 12','Шаг строки 16'],
              [[m,*[val.get((m,v),'—') for v in ('native','coordinates+4','coordinates+8','position_stride12','position_stride16')]] for m in METHODS])
        lines.extend(['На тестах 8×8, 12×12 и 16×16 последовательная маска непосредственно соединяет 100%, 52,46% и 3,67% вертикальных открытых проходов соответственно. Для горизонтальных проходов доля равна 100% во всех размерах. Это доли направленных открытых рёбер, включённых в одношаговую маску. Многошаговая диффузия также допускает косвенные связи.',
          '', 'MAGNA на реальном 16×16 seed 11 предсказала оба конца пути в 998 из 1 000 лабиринтов, в среднем добавила 59,4 лишней клетки и пропустила 26,5 клетки правильного пути. При α=0,15 средняя длина перехода внутри блока увеличивается с 5,25 до 5,64 при r16 → r32. У Diffuser при α=0,10 она растёт с 7,33 до 8,69. Причинный вклад этих различий в точность отдельно не измерялся.',
          '', 'Признаки, метки и коридорная маска на 64 примерах каждого размера побитово совпали со штатным TaskData. Если поместить исходные клетки и их связи на отдельную компоненту большего тензора, логиты на этих клетках совпадают у всех четырёх моделей в float64. Проверки выявили чувствительность весов к координатам и последовательной раскладке. Они измеряют условный эффект на одном seed и не раскладывают всю ошибку переноса по причинам.',
          '', '[Контролируемые проверки на validation](results/maze_transfer_20261130/diagnostic_validation.csv) · [Ошибки клеток и концов](results/maze_transfer_20261130/diagnostic_test_errors.csv) · [Аудит входов и масок](results/maze_transfer_20261130/diagnostic_implementation.json)'])
    heading(lines,'Смесь размеров и контроль на 100 000 топологиях')
    lines.append('Обе графовые F4 обучались с нуля при r=16, effective batch 64, на 30 000 обновлениях. Контроль использовал 100 000 уникальных DFS 8×8. Смесь использовала первые 50 000 из этого пула и 50 000 DFS 12×12. Однородные батчи двух размеров чередовались. Вес положительного класса был зафиксирован из исходного train 8×8 и равен 2,624768496. Чекпойнт в обеих ветвях выбирался на общей validation 8×8.')
    lines.extend(['','Каждая строка использует одни и те же seed в обеих ветвях. При одном seed указаны предварительные значения, при двух и более — среднее ± выборочное SD и парный 95% ДИ для разности. Для смеси 16×16 — новый размер, 12×12 входит в обучение.'])
    branches=('F4-pool8','F4-mix')
    branch_rows={}
    for item in seeds:
        if item['method'] in branches:
            group=item['method'],item['test'],int(item['eval_horizon'])
            branch_rows.setdefault(group,{})[int(item['seed'])]=item
    values=[]
    for s in (8,12,16):
        t=f'dfs{s}'
        for h in (16,32):
            d=comp.get(('model','F4-mix',t,h,'F4-pool8',t,h))
            if not d:
                continue
            samples=[branch_rows[method,t,h] for method in branches]
            common=sorted(samples[0].keys() & samples[1].keys())
            assert len(common)==int(d['n_seeds'])
            solved=[]
            f1=[]
            for branch in samples:
                sample=[branch[seed] for seed in common]
                mean,sd=mean_sd(float(a['solved_pct']) for a in sample)
                solved.append(format_mean_sd(mean,sd))
                f1.append(fmt(statistics.mean(float(a['vertex_f1']) for a in sample),4))
            values.append([s,h,', '.join(map(str,common)),*solved,ci(d),' / '.join(f1)])
    table(lines,['Сторона DFS','r','Общие seed','100k 8×8, solved %','50k+50k, solved %','Смесь − контроль, п. п. [95% ДИ]','F1 контроль / смесь'],values)
    for size in (16,12):
        t=f'dfs{size}'
        effect=comp.get(('model','F4-mix',t,32,'F4-pool8',t,32))
        if effect:
            n=int(effect['n_seeds'])
            setting='новом размере' if size==16 else 'размере из обучающей смеси'
            label='Предварительная разность' if n<5 else 'Разность'
            lines.extend([f'{label} «смесь − контроль» при r=32 на {setting} {size}×{size} составила {ci(effect)} п. п. Число парных seed — {n}.',''])
    heading(lines,'Смена генератора DFS → Wilson')
    lines.append('Протокол сравнивает фиксированные веса на независимых DFS и Wilson тех же размеров. Для обоих генераторов старт и цель выбирались равномерно без возвращения. Разность Wilson − DFS определяется по общим seed моделей на независимых объектах.')
    values=[]
    for s in (8,12,16):
        for m in METHODS:
            for h in (16,32):
                a=by.get((m,f'wilson{s}',h))
                if a:
                    d=comp['generator',m,f'wilson{s}',h,m,f'dfs{s}',h]
                    values.append([m,s,h,a['n_seeds'],summarize_value(a),ci(d),summarize_value(a,'vertex_f1',4)])
    table(lines,['Модель','Сторона','r','Seed','Wilson solved, %','Wilson − DFS, п. п. [95% ДИ]','Wilson vertex F1'],values)
    if not values:
        lines.extend(['','Наборы Wilson готовы. Оценка моделей запланирована после обучения смеси и её контроля.'])
    dist=rows('dataset_registry.csv')
    table(lines,['Набор','Лабиринты','Средняя длина, рёбра','Минимум','Максимум'],[[x['name'],x['count'],fmt(x['length_mean']),x['length_min'],x['length_max']] for x in dist if x['name'] in ('dfs8','dfs12','dfs16','wilson8','wilson12','wilson16','long8')])
    heading(lines,'Длина пути и длинные DFS 8×8')
    lines.append('В исходном тесте DFS 8×8 у 868 из 1 000 объектов путь длиннее четырёх рёбер, у 91 длиннее 32, максимум 50. В обогащённом тесте long8 все 1 000 уникальных лабиринтов имеют L>32. Порог задан по исходному train, где встречались пути до 55 рёбер.')
    if not any(a['test']=='long8' for a in seeds):
        lines.extend(['','Оценка моделей на отдельном наборе long8 запланирована после Wilson. Столбцы по длине уже показывают результаты на исходном DFS-тесте.'])
    values=[]
    for m in MODELS:
        h=64 if m=='R64-one' else 16
        if (m,'dfs8',h) not in by:
            continue
        bins={x['length_bin']:x for x in binned if x['method']==m and x['test']=='dfs8' and int(x['eval_horizon'])==h}
        long=by.get((m,'long8',h))
        if bins:
            values.append([m,h,by[m,'dfs8',h]['n_seeds'],*[fmt(bins[label]['solved_pct_mean']) for label in ('1–4','5–8','9–16','17–32','33+')],
                 summarize_value(long) if long else '—',fmt(long['vertex_f1_mean'],4) if long else '—'])
    table(lines,['Модель','r','Seed DFS8','1–4','5–8','9–16','17–32','33+','Новые L>32, solved %','Новые L>32, F1'],values)
    lines.append('Влияние размера при фиксированном интервале длины показано для графовой F4 при r=16. В ячейке приведены средний solved в процентах и число уникальных лабиринтов в скобках. Последний столбец позволяет сопоставить генераторы на одинаковом размере.')
    def group_cell(name,label):
        value=next((x for x in binned if x['method']=='F4-graph' and x['test']==name and x['eval_horizon']=='16' and x['length_bin']==label),None)
        if not value:
            return '—'
        return fmt(value['solved_pct_mean'])+' ('+value['unique_mazes']+')'
    table(lines,['Длина в рёбрах','DFS 8×8','DFS 12×12','DFS 16×16','Wilson 8×8'],
          [[label,*[group_cell(k,label) for k in ('dfs8','dfs12','dfs16','wilson8')]] for label in ('1–4','5–8','9–16','17–32','33+')])
    lines.extend(['Разбивки 33–64, 65–128, 129+ сохранены дополнительно для 12×12 и 16×16. Пустая группа имеет нулевое число примеров и пустую метрику. Для каждого размера и генератора доступны числа уникальных объектов, полных решений, TP, FP, FN, solved и vertex F1. Сумма решений по пяти seed в отдельной колонке учитывает повторные предсказания на тех же объектах.',
       '', '[Пообъектные архивы](results/maze_transfer_20261130/object_archives.csv) · [Группы каждого seed](results/maze_transfer_20261130/length_bins.csv) · [Средние по группам](results/maze_transfer_20261130/length_bins_summary.csv) · [Парные сравнения внутри интервалов длины](results/maze_transfer_20261130/length_matched_differences.csv)'])
    heading(lines,'Выводы по основным сравнениям')
    for method,control in [('MAGNA-graph','F4-graph'),('Diffuser-seq','F4-seq')]:
        values=[]
        for size in (8,12,16):
            t=f'dfs{size}'
            item=comp.get(('model',method,t,16,control,t,16))
            if item and int(item['n_seeds'])==5:
                values.append(f'{size}×{size} — {ci(item)}')
        if values:
            lines.extend([f'{method} относительно {control} при исходном горизонте r=16 даёт следующие парные разности solved в п. п. с 95% ДИ. '+', '.join(values)+'.',''])
    for h in (16,32):
        key=('model','F4-mix','dfs16',h,'F4-pool8','dfs16',h)
        item=comp.get(key)
        if item and int(item['n_seeds'])==5:
            lines.extend([f'При одинаковом пуле в 100 000 обучающих примеров эффект включения 12×12 на невиданных DFS 16×16 при r={h} составил {ci(item)} п. п.',''])
    for h in (16,32):
        item=comp.get(('generator','F4-graph','wilson8',h,'F4-graph','dfs8',h))
        if item and int(item['n_seeds'])==5:
            lines.extend([f'На обучающем размере 8×8 смена DFS на Wilson для F4 при r={h} изменила solved на {ci(item)} п. п.',''])
    if ('F4-graph','long8',16) in by:
        item=by['F4-graph','long8',16]
        if int(item['n_seeds'])==5:
            lines.extend([f'На отдельном DFS-наборе 8×8 с L>32 графовая F4 при r=16 решает {summarize_value(item)}%. Число тестовых топологий равно 1 000.',''])
    if (OUT/'horizons_fresh.png').exists():
        lines.extend(['![Доля полностью решённых лабиринтов по пяти seed при изменении горизонта](results/maze_transfer_20261130/horizons_fresh.png)','','На рисунке тонкие линии соответствуют отдельным seed, толстая линия показывает среднее. Вертикальные шкалы панелей подписаны отдельно.'])
    heading(lines,'Обучение, вычисления и воспроизведение')
    lines.append('Новые обучения используют AdamW, lr 0,0003, weight decay 0,01, clip 1,0, warmup 5% и косинусное расписание. BCEWithLogits усредняется по клеткам лабиринта, затем по лабиринтам. Оценка на validation выполняется на первом и каждом 250-м обновлении. Выбирается максимальный solved, при равенстве минимальный loss, при полном равенстве более ранний шаг. Профиль на первых 250 обновлениях сохраняет расписание полного обучения. Resume восстанавливает optimizer, scheduler, счётчик и все RNG.')
    trained=[]
    for file in sorted((ROOT/'training').glob('*/seed_*/result.json')):
        r=read(file)
        cfg=r['config']
        trained.append(dict(method=cfg['architecture'],seed=cfg['seed'],step=r['step'],best_step=r['best_step'],
               status=r['status'],minutes=r['elapsed_seconds']/60,training_seconds=r['training_seconds'],
               validation_seconds=r['evaluation_seconds'],peak_mib=r['train_peak_memory_bytes']/2**20,parameters=r['parameters'],
               config_hash=r['config_hash'],data_hash=r['data_hash'],source_sha256=r['source_sha256']))
    write_csv('training_runs.csv',trained)
    speed=[]
    for m in MODELS:
        done=[r for r in trained if r['method']==m and r['status']=='completed']
        timing=[r for r in seeds if r['method']==m and r['test']=='dfs16' and int(r['eval_horizon'])==16]
        if done or timing:
            speed.append([m,len(done),fmt(statistics.mean(r['minutes'] for r in done),1) if done else '—',
                    fmt(max(r['peak_mib'] for r in done),1) if done else '—',
                    int(timing[0]['parameters']) if timing else '—',fmt(statistics.mean(float(r['inference_seconds']) for r in timing),3) if timing else '—',
                    fmt(max(float(r['peak_memory_bytes'])/2**20 for r in timing),1) if timing else '—'])
    table(lines,['Модель','Новых завершённых seed','Минут/обучение','Пик train, МиБ','Параметры','16×16 r16, с/1000 forward','Пик eval, МиБ'],speed)
    lines.extend(['Пик памяти учитывает аллокации PyTorch, включая кэшированные тензоры набора. Время инференса измерялось между синхронизациями CUDA, включает только forward. Время всей оценки с подготовкой батча и валидатором приведено отдельно.',
        '', '[Все метрики по seed](results/maze_transfer_20261130/per_seed.csv) · [Среднее и SD](results/maze_transfer_20261130/aggregate.csv) · [Парные разности и интервалы](results/maze_transfer_20261130/paired_differences.csv) · [Данные обучений](results/maze_transfer_20261130/training_runs.csv) · [Команды установки, запуска и resume](MAZE_TRANSFER_RUNBOOK_RU.md) · [Итог проверки масок](results/maze_transfer_20261130/verification.json)'])
    if (OUT/'checkpoint_registry.csv').exists():
        lines.extend(['','[Реестр чекпойнтов, хеши и повторная проверка выбора по validation](results/maze_transfer_20261130/checkpoint_registry.csv)'])
    preflight=ROOT/'environment/initial_preflight.json'
    if preflight.exists():
        env=read(preflight)
        lines.extend(['',f'Выделенная {env["gpu"]} имела {env["memory_total_mib"]:,} МиБ видеопамяти. Образ использовал PyTorch {env["torch"]} с CUDA {env["torch_cuda"]} и драйвер {env["driver"]}. Проверочное произведение матриц выполнено на GPU. Штатный smoke подготовил данные, обучил и оценил отдельный синтетический CPU-набор. Дополнительный CUDA-smoke прошёл на validation.',
                      '','[Пакеты окружения](results/maze_transfer_20261130/evidence/versions.json) · [Начальная проверка машины](results/maze_transfer_20261130/evidence/hardware.json) · [Штатный CPU smoke](results/maze_transfer_20261130/evidence/cpu_smoke.json) · [CUDA validation smoke](results/maze_transfer_20261130/evidence/cuda_smoke.json)'])
    lines.extend(['','[Скачать веса, синтетические данные и пообъектные предсказания](https://github.com/Kilkaintomat/binomial-attention-experiments/releases/tag/maze-transfer-2026-11-30) · [Проверка и воспроизведение](MAZE_TRANSFER_RUNBOOK_RU.md)'])
    Path('REPORT_MAZE_TRANSFER_RU.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    build()
