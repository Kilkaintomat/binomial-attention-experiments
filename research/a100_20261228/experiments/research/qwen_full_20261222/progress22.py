"""Read-only status for the detached queue. Run with python3 progress22.py."""
from pathlib import Path
from collections import Counter
import csv,json,time,datetime
base=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
clock=read(base/'clock.json')
deadline=clock['start']+clock['hours']*3600
tz=datetime.timezone(datetime.timedelta(hours=3))
print('Окно до',datetime.datetime.fromtimestamp(deadline,tz).strftime('%d.%m.%Y %H:%M:%S МСК'),f"({max(0.,deadline-time.time())/3600:.2f} ч осталось)")
plan=list(csv.DictReader((base/'PLAN.csv').open()))
print('Группы',dict(Counter(r['status'] for r in plan)))
print('Далее',', '.join([r['group'] for r in plan if r['status']=='pending'][:5]))
runs=base/'results'
paths=[p.parent for p in runs.glob('*/*/spec.json')]
ok=[p for p in paths if (p/'done.json').exists()]
err=[p for p in paths if (p/'failed.json').exists()]
print('Готовых заданий',len(ok),'из',len(paths),'с созданной спецификацией. Ошибок после повтора',len(err))
for d in err[-4:]:print('Ошибка',d.relative_to(base))
for d in sorted(set(paths)-set(ok+err)):
    logs=sorted(d.glob('attempt_*.log'),key=lambda p:p.stat().st_mtime)
    if not logs:continue
    print('Последняя попытка',logs[-1].relative_to(base))
    print(json.dumps(read(d/'progress.json'),ensure_ascii=False)[:340])
print('Журнал')
print('\n'.join((base/'journal/events.md').read_text().splitlines()[-5:]))
