"""Read-only interim validation table. All per-order metrics remain accessible in JSON."""
import json
from pathlib import Path
from statistics import mean
def read(p):return json.loads(Path(p).read_text())
def rows():
    yield '# Qwen3.5 · пилоты на валидации\n'
    yield 'Для Maze приведена доля точно восстановленных путей. Для p-hop приведена точность. Для остальных задач показана средняя полнота по представленным классам. Разность вычисляется как Binomial минус Vanilla. В таблицу входят только полностью завершённые пары.\n'
    yield '| Условие | Seed | Срез | Vanilla, % | Binomial, % | Δ, п. п. |'
    yield '|---|---:|---|---:|---:|---:|'
    for spec in ['A.json','B.json']:
        jobs=read(spec)
        for a,b in zip(jobs[::2],jobs[1::2]):
            paths=[Path('runs')/j['name']/'done.json' for j in (a,b)]
            if not all(p.is_file() for p in paths):continue
            base,binom=map(read,paths)
            assert all(base[k]==binom[k] for k in ('init','stream','parameters'))
            metric={'maze':'exact','phop':'accuracy'}.get(a['task'],'macro_recall')
            for k,stats in base['validation'].items():
                va,vb=stats[metric],binom['validation'][k][metric]
                yield f"| {a['name'].split('-')[1][:-1]} | {a['seed']} | {k} | {100*va:.2f} | {100*vb:.2f} | {100*(vb-va):+.2f} |"
    yield '\nДлительность обучения, расход памяти и хеши пар хранятся в done.json каждой модели. Для сравнения по времени используются только пары с расхождением до 5% в файле time_pairs.json. Результаты замороженной модели и адаптеров хранятся отдельно в runs/transfer.'
if __name__=='__main__':print('\n'.join(rows()))
