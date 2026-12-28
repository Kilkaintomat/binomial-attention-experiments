"""Run with python3 -B, no GPU context needed."""
from pathlib import Path
import os,json,time,sys,datetime
base=Path(__file__).resolve().parent
os.environ.update(DIST=str(base),LINKS=str(base.parent),LV=str(base.parent.parent/'ba_loop27'))
from plan28 import ROOT,STATE,OUT,V,JOBS,read,complete,P
def info():
    done=complete()
    raw=read(ROOT/'STATUS.json',{})
    primary=raw.get('stage') or raw.get('status')
    a={}
    for n in [500,2000]:
        for arm in (['2a','2b','2c','2d'] if n==500 else ['ctrl','2a','2b']):
            paths=[V/f'{arm}_{s}_{n}' for s in (11,22,33)]
            if n==2000 and not any(p.exists() for p in paths):continue
            val=[len(list(p.glob('v*.json'))) for p in paths]
            steps=[n if (p/'done.json').exists() else read(p/'progress.json',{}).get('step',0) for p in paths]
            sel=read(V/f'{arm}_{n}_r.json',{}).get('r')
            z={'steps':steps,'validation':val,'r':sel}
            if sel:
                for d in [12,16,32]:
                    vals=[read(p/f'v{d}_0_{sel}.json',{}).get('result',{}).get('accuracy') for p in paths]
                    if None not in vals:z['D'+str(d)]=round(sum(vals)*100/3,2)
            a[arm+'_'+str(n)]=z
    live={k:read(STATE/'current'/(k+'.json'),{}) for k in ('main','pair','quad0','quad1','solo')}
    if not live['main']:live['main']={'job':primary,'status':raw.get('status'),'pid':raw.get('pid')}
    pending={k:0 for k in ('06','07','08','09','10','11','12','12a')}
    for k in JOBS:
        if k not in done:pending['12a' if k.startswith('12a') else k[:2]]+=1
    errors={f.stem:read(f) for f in (STATE/'errors').glob('*.json') if f.stem not in done and ('@04' not in done or not f.stem.startswith('04.'))}
    return dict(at=time.strftime('%FT%T%z'),primary=raw,live=live,vt=a,
        extends=read(V/'extend.json'),done=len(done.intersection(JOBS)),total=len(JOBS),remaining=pending,
        errors=errors,finished=(STATE/'FINISHED.json').exists())
if __name__=='__main__':
    i=info()
    if '--json' in sys.argv:print(json.dumps(i,indent=2,ensure_ascii=False));sys.exit()
    print(i['at'],'  legacy',i['primary'].get('status'),i['primary'].get('stage'),'  finished',i['finished'])
    for k,n in [(lane,lane) for lane in ('main','pair','quad0','quad1','solo')]:
        v=i['live'][k]
        print(n.ljust(13),v.get('status',''),v.get('job',''),time.strftime('%H:%M:%S',time.localtime(v['at'])) if 'at' in v else '')
    for k,v in i['vt'].items():print(k,v)
    print('Продление до 2000',i['extends'])
    print('Этапы 6–12а',i['done'],'/',i['total'],'осталось по этапам',i['remaining'])
    print('Ошибки',i['errors'])
