"""Recompute the aggregate, seed and paired tables using Python 3 and the supplied CSV files."""
from pathlib import Path
from statistics import mean, median
import csv
from collections import Counter

def read(name):
    with (Path(__file__).parent / 'data' / (name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

points = read('evaluations')
cols = 'D chains filler budget arm seed shuffled'.split()
assert len(points) == len({tuple(p[k] for k in cols) for p in points}) == 1187
done = [p for p in points if int(p['n'])]
assert len(done)==1165 and sum(int(p['n']) for p in points)==582500
for p in points:
    if p['n']=='0':
        assert [p[k] for k in cols[:4]]==['64','4','noise','4096']
        assert not p['exact'] and not p['correct']
        continue
    assert int(p['n']) == sum(int(p[k]) for k in ('correct','other_chain','outside')) == 500
    assert abs(float(p['exact'])-int(p['correct'])/500)<1e-10
    assert int(p['r']) == (2*(int(p['D'])+1) if p['arm'] in ('1b','2c') else 0)
    assert bool(p['choice']) == (p['shuffled']=='1')
    if p['chains']=='1': assert int(p['other_chain'])==0

def same(p,r,keys):
    return all(r[k]==p[k] or (k=='chains' and r[k]=='all') for k in keys.split())

def close(x,y):
    assert abs(float(x)-y)<1e-6,(x,y)

summary = read('summary')
assert len(summary)==200
for r in summary:
    g=[p for p in done if same(p,r,'D chains shuffled arm')]
    c=r['chains']
    n=(12 if c=='all' else 4)-int(r['D']=='64' and c in ('all','4'))
    seeds=['11'] if r['arm'] in ('base','large') else ['11','22','33']
    assert len(g)==int(r['rows'])<=int(r['expected'])==n*len(seeds)
    if len(g)<n*len(seeds):
        assert not any(r[k] for k in r if k.endswith('_pct'))
        continue
    assert Counter(p['seed'] for p in g)==Counter({s:n for s in seeds})
    for k,j in [('exact','correct'),('other_chain','other_chain'),('outside','outside')]:
        close(r[k+'_pct'],mean(int(p[j]) for p in g)/5)
    if c in ('2','4') and r['shuffled']=='1':
        close(r['choice_pct'],100*mean(float(p['choice']) for p in g))
    else: assert not r['choice_pct']

for r in read('seeds'):
    g=[p for p in done if same(p,r,'D chains arm seed') and p['shuffled']=='0']
    assert len(g)==int(r['conditions'])
    close(r['exact_pct'],100*mean(float(p['exact']) for p in g))

pairs = read('paired')
assert len(pairs)==112
for r in pairs:
    g=[p for p in done if same(p,r,'D chains filler budget shuffled')]
    def acc(b):
        a=[p for p in g if p['arm']==b]
        assert sorted(int(p['seed']) for p in a)==[11,22,33]
        return mean(float(p['exact']) for p in a)
    delta=100*(acc('1b')-acc('ctrl'))
    close(r['delta_pp'],delta)
    hist=[int(r[k]) for k in 'n_m3 n_m2 n_m1 n_0 n_p1 n_p2 n_p3'.split()]
    assert sum(hist)==500
    close(r['delta_pp'],sum(i*v for i,v in zip(range(-3,4),hist))/15)
    assert float(r['lo95_pp'])<=delta<=float(r['hi95_pp'])
for d in ('4','8','16','32','64'):
    q=[r for r in pairs if r['D']==d and r['shuffled']=='0']
    print('D'+d, 'paired 1b - ctrl, >=5pp and CI > 0',sum(float(r['delta_pp'])>=5 and float(r['lo95_pp'])>0 for r in q),'/',len(q))
for large in (False,True):
    a=[p for p in read('performance') if (p['arm']=='large')==large and p['check']=='prefix']
    assert len(a)==(12 if large else 343) and all(p['exact_match']=='True' for p in a)
    print('35B' if large else '2B','median of first-batch ratios',round(median(float(p['reference_s'])/float(p['trial_s']) for p in a),2))
print('OK')
