from base import *
def work():
    if not run('B1','tiny.py',120,mode='audit'):return 'ошибка аудита'
    for k,fmt,mode in [(2,'short','memo'),(3,'short','new'),(4,'pad','new'),(5,'facts','new'),(6,'facts','curr')]:
        options=[]
        for j,(dim,blocks) in enumerate(((256,4),(384,4),(384,8))):
            for idx,lr in enumerate((.0003,.001,.003)):
                name=f'B{k}_d{dim}_l{blocks}_{idx}'
                steps=2000 if k==2 else 12000 if k==6 or j else 4000
                v=run(name,'tiny.py',int(steps*(.04 if k<=3 else .1)*(dim/256)**2*(blocks/4)+120),limit=stopat()-88*3600,mode=mode,fmt=fmt,steps=steps,lr=lr,dim=dim,blocks=blocks)
                if v.get('passed'):
                    options.append((v['direct'],name))
                    if k!=6:break
                if time.time()>=stopat()-88*3600:break
            if options or k==2 or time.time()>=stopat()-88*3600:break
        if not options:
            log(f'B{k} · порог не пройден, последующие малые сравнения заблокированы')
            return f'B{k} не пройден'
        pick=max(options)[1];put(f'B{k}.json',dict(pick=pick));log(f'B{k} · порог пройден · {pick}');status()
    return 'B пройден'
if __name__=='__main__':
    msg=work();put('B_end.json',dict(message=msg,at=now()));log(msg);status()
