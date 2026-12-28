"""Read-only live inspection. Does not launch work or touch held-out data."""
from common18 import *
import statistics,datetime
def main():
    c=read('clock.json');start=c['start']
    zone=datetime.timezone(datetime.timedelta(hours=3))
    print('Окно до',datetime.datetime.fromtimestamp(start+c['hours']*3600,zone).strftime('%d.%m %H:%M МСК'))
    print('Завершено',len(list(ROOT.glob('*/*/done.json'))),'заданий. Ошибок после повтора',len(list(ROOT.glob('*/*/failed.json'))))
    for f in ROOT.glob('*/*/spec.json'):
        d=f.parent
        if not (d/'done.json').exists() and not (d/'failed.json').exists():
            print(d.name,read(d/'progress.json','ожидает'))
    path=directory(0)/'intervene'
    for f in sorted(path.glob('*/accuracy.csv')):
        with f.open() as stream:rows=list(csv.DictReader(stream))
        print(f.parent.name,' '.join('D'+str(k)+'='+format(statistics.mean(float(r['accuracy']) for r in rows if int(r['depth'])==k),'.2%') for k in sorted({int(r['depth']) for r in rows})))
    repeat=read(directory(0)/'repeat/done.json')
    if repeat:print('Порог шума',format(repeat['noise'],'.2%'))
    print('Последние события')
    print('\n'.join(Path('journal/events.md').read_text().splitlines()[-4:]))
if __name__=='__main__':main()
