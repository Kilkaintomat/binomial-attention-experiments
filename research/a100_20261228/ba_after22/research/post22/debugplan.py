from base import *
def retry():
    if not Path('extraB.json').exists():put('extraB.json',dict(end=time.time()+14400))
    end=read('extraB.json')['end']
    for k,fmt in [(3,'short'),(4,'pad'),(5,'facts'),(6,'facts')]:
        if read(f'B{k}.json'):continue
        wins=[]
        for i,lr in enumerate((.0003,.001,.003)):
            if time.time()>=end:break
            name=f'B_extra_{k}_{i}'
            z=run(name,'tiny.py',6000,limit=end,seed=11,fmt=fmt,mode='curr' if k==6 else 'new',dim=384,blocks=8,steps=12000 if k==6 else 24000,lr=lr)
            if z.get('passed'):
                wins.append((z['direct'],name))
                if k<6:break
        if not wins:return None
        put(f'B{k}.json',dict(pick=max(wins)[1]))
    return read('B6.json')
