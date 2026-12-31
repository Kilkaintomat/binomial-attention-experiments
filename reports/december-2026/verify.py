"""Recompute headline figures from the public CSV files with Python 3."""
import csv, io, zipfile, hashlib
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parent/'data'
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))
def pick(a,**kw):
    return [x for x in a if all(x[k]==str(v) for k,v in kw.items())]
def avg(a,k):
    return mean(float(x[k]) for x in a)
def check(v,target,tol=.005001):
    assert abs(v-target)<tol,(v,target)

for entry in rows('sources'):
    f=D.parents[2]/entry['file']
    if f.is_file():
        assert hashlib.sha256(f.read_bytes()).hexdigest()==entry['sha256']
assert len(rows('sources'))==14
a=rows('R1_seed')
for depth,sh,target in [(32,0,99.61),(48,0,99.28),(64,0,98.60),(64,1,25.13)]:
    group=pick(a,arm='1b',D=depth,r=2*depth,shuffle=sh)
    assert len(group)==3
    check(100*avg(group,'accuracy'),target)
print('R1 paired comparisons',len(rows('R1_paired')))
for r,target in [(64,95.18),(96,96.55)]:
    group=pick(rows('R4_seed'),arm='2c',mode='question',r=r)
    check(100*avg(group,'d32_0'),target)
    check(avg(group,'fine_eval_change'),1.36)
    check(avg(group,'wiki_change'),1.07)
raw=rows('R5_seed')
locked=rows('R5_locked')
assert len(raw)==2880 and len(locked)==480
for row in locked:
    group=pick(raw,sharp=row['variant'],**{k:row[k] for k in ('arm','L','C','D','shuffle','dist')})
    assert sorted(x['seed'] for x in group)==['11','22','33']
    check(avg(group,'accuracy'),float(row['accuracy']),1e-8)
for c,target in [(4,97.53),(8,57.29),(16,37.50)]:
    check(100*avg(pick(locked,arm='1b',L=128,D=128,C=c,dist=0,shuffle=0,variant='top1'),'accuracy'),target)
print('R5 full grid and fixed sharpening checked')
check(100*avg(pick(rows('R6_seed'),method='TAIL',group='all'),'change'),59.68)
maze=rows('R7_seed')
timing=rows('R7_timing')
for ds,n in [('validation8',8),('confirm12',12),('confirm16',16)]:
    def scores(model,t):
        group=pick(maze,dataset=ds,model=model,T=t,reach=128)
        assert len(group)==len(set(x['seed'] for x in group))==10
        return {x['seed']:float(x['solved']) for x in group}
    def ms(m):
        return float(pick(timing,model=m,size=n,batch=64,mode='raw',task='forward',reach=128)[0]['median_ms'])
    a=scores('Loop4x16',4)
    for m in ['R64-one','R64-short']:
        b=scores(m,128)
        ref=pick(rows('R7_paired'),contrast=ds+' Loop4x16 vs '+m,n=10)[0]
        check(mean(a[k]-b[k] for k in a),float(ref['mean']),1e-8)
        check(ms(m)/ms('Loop4x16'),float(ref['forward_speedup']),1e-8)
    print(ds,'Loop4x16',round(mean(a.values()),2),'F4',round(mean(scores('F4-graph',4).values()),2))
for split,target in [('dev8',.00105),('val12',4.9727)]:
    check(100*avg(pick(rows('R8_seed'),arm='5d',split=split,r=16),'edge'),target,.00001)
for arm,target in [('O1',57.62),('repeat',58.30)]:
    check(100*avg(pick(rows('TM1'),branch=arm,S=8),'accuracy'),target)
g=rows('E4')
base={(x['task'],x['D']):float(x['accuracy']) for x in g if x['r']=='0'}
check(100*mean(float(x['accuracy'])-base[x['task'],x['D']] for x in g if x['r']!='0'),-1.72)
with zipfile.ZipFile(D/'17_diagnostics.zip') as ar:
    def subset(f):
        return pick(list(csv.DictReader(io.TextIOWrapper(ar.open(f),encoding='utf8'))),source='doc',position='body')
    for x in rows('17_summary'):
        sub='17/'+x['model']+'/'
        st=subset(sub+'states.csv')
        att=pick(subset(sub+'attention.csv'),target='next')
        mid=len(st)//2
        check(avg([t for t in att if int(t['t'])>=mid],'tv'),float(x['tv']),.00001)
        check(1-avg([t for t in st if int(t['t'])>mid],'residual'),float(x['linear']),.0001)
for fn in D.glob('*.zip'):
    with zipfile.ZipFile(fn) as ar:
        assert ar.testzip() is None
print('OK')
