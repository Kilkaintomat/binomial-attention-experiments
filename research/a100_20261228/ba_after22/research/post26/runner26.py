from common26 import *
import csv,subprocess,signal
ORDER26=(1,4,2,3)
OUT.mkdir(exist_ok=True)
def log26(text):
    s=stamp()+' '+text;append(HERE/'events.log',s);print(s,flush=True)
def update(status,active=None):
    rows=[]
    for p in sorted(OUT.glob('*/spec.json')):
        d=p.parent
        label='done' if (d/'done.json').is_file() else 'failed' if (d/'failed.json').is_file() else 'pending'
        prog=read(d/'progress.json',{})
        rows.append(dict(name=d.name,state=label,progress=prog))
    put(HERE/'STATUS.json',dict(at=stamp(),status=status,active=active,jobs=rows))
    lines=['# Очередь 26 декабря','',stamp()+' · '+status,'','1. VT на Qwen3.5-2B','4. Обучение правых связей обязательно сразу после 1','2. Maze','3. Диагностика D0/D1','']
    for k in ('selection','decision4','stage4_start','selection4','maze_gate','tiny_gate'):
        if (OUT/f'{k}.json').exists():lines.append(k+' '+str(read(OUT/f'{k}.json'))[:520]+'\n')
    for v in rows:lines.append('* '+v['name']+' · '+v['state']+' '+str(v['progress'])[:190])
    (HERE/'STATUS.tmp').write_text('\n'.join(lines)+'\n');(HERE/'STATUS.tmp').replace(HERE/'STATUS.md')
def job(name,script,limit,until=None,**args):
    d=OUT/name;d.mkdir(exist_ok=True)
    spec=dict(name=name,script=script,**args)
    assert read(d/'spec.json',spec)==spec
    put(d/'spec.json',spec)
    if read(d/'done.json'):return read(d/'done.json')
    if read(d/'failed.json'):return None
    for attempt in (1,2):
        end=d/f'exit{attempt}.json'
        if end.exists():continue
        start=time.time();expires=min(until or float('inf'),start+limit)
        if start>=expires:break
        log26(f'{name} start {attempt}');update('running',name)
        with (d/f'run{attempt}.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-Bu',str(HERE/script),str(d)],env=dict(os.environ,TRY=str(attempt)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(8,))
            try:
                while p.poll() is None and time.time()<expires:
                    try:p.wait(timeout=min(30,max(0,expires-time.time())))
                    except subprocess.TimeoutExpired:update('running',name)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(20)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        put(end,dict(seconds=time.time()-start,code=p.returncode))
        if p.returncode==0 and read(d/'done.json'):
            log26(name+' done');update('running');return read(d/'done.json')
        log26(f'{name} attempt {attempt} ended {p.returncode}')
    put(d/'failed.json',dict(at=stamp(),error='timeout or two attempts'));update('running')
    return None
def lookup(name):
    with (OUT/name/'metrics.csv').open() as f:
        return {(r['mode'],int(r['r']),int(r['depth']),r['order']):r for r in csv.DictReader(f)}
def vt():
    if read(OUT/'decision4.json'):return
    for phase in ('select','fresh'):
        ok=[]
        for seed in SEEDS:
            ok.append(job(f'1_{phase}_{seed}','vt26.py',3600 if phase=='select' else 12000,seed=seed,phase=phase))
        if not all(ok):
            put(OUT/'decision4.json',dict(eligible=False,reason='missing VT pair'));return
        values=[lookup(f'1_{phase}_{seed}') for seed in SEEDS]
        assert all(z.keys()==values[0].keys() for z in values)
        seen={}
        for g in values:
            for (m,r,d,o),z in g.items():assert seen.setdefault((d,o),z['hash'])==z['hash']
        if phase=='select':
            means=[(st.mean(float(z[m,r,12,'direct']['acc']) for z in values),-r,m=='raw',m)for m in ('raw','top1')for r in RS]
            val,r,_,m=max(means)
            selection=dict(mode=m,r=-r,mean_d12=val)
            assert read(OUT/'selection.json',selection)==selection
            put(OUT/'selection.json',selection);log26('selected '+str(selection))
        else:
            assert len(values[0])==320
            sel=read(OUT/'selection.json');results=[]
            for o in ('direct','shuffle'):
                for depths in [list(range(1,9)),[16],[32],[16,32]]:
                    for metric in ('acc','all4'):
                        scores=lambda m,r:[st.mean(float(z[m,r,d,o][metric])for d in depths) for z in values]
                        b=scores('plain',1)
                        for m in ['raw','top1','left','right','wrong']:
                            for r in RS:
                                a=scores(m,r)
                                s=stats26([j-i for i,j in zip(b,a)])
                                results.append(dict(order=o,depth=','.join(map(str,depths)),metric=metric,mode=m,r=r,base=st.mean(b),value=st.mean(a),**s))
                                if depths==[16,32] and metric=='acc' and o=='direct' and (m,r)==(sel['mode'],sel['r']):target=s
                                if depths==[32] and metric=='acc' and o=='direct' and (m,r)==('right',64):rhs=st.mean(a)
            table(OUT/'vt_paired.csv',results)
            result=dict(eligible=target['delta_pp']<5 and rhs>.80,selected=sel,right_d32=rhs,**target)
            put(OUT/'decision4.json',result);log26('P4 '+str(result))
def main():
    log26('queue running');update('running')
    try:vt()
    except Exception as e:
        import traceback
        traceback.print_exc();log26('VT failed '+repr(e))
        put(OUT/'decision4.json',dict(eligible=False,reason='analysis failed'))
    while not (HERE/'next.ready').exists():
        update('awaiting verified modules');time.sleep(30)
    put(OUT/'order.json',dict(order=ORDER26,stage4='mandatory',thresholds='diagnostic only'))
    import stages26
    for stage in (stages26.train,stages26.maze,stages26.tiny):
        try:stage(job,log26)
        except Exception as e:
            import traceback
            traceback.print_exc();log26('error '+stage.__name__+' '+repr(e))
            put(OUT/(stage.__name__+'_error.json'),dict(error=repr(e)))
    state='finished with errors' if list(OUT.glob('*/failed.json')) or list(OUT.glob('*_error.json')) else 'finished'
    log26(state);update(state)
if __name__=='__main__':main()
