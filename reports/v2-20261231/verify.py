"""Run with python3 verify.py from any directory. Standard library only."""
import csv
from pathlib import Path
from statistics import median, mean

def rows(name):
    with (Path(__file__).parent / 'data' / (name+'.csv')).open() as f:
        return list(csv.DictReader(f))

points = rows('evaluations')
running = rows('running')
keys = 'D chains filler budget arm seed shuffled'.split()
assert len({tuple(r[k] for k in keys) for r in points + running}) == len(points)+len(running) == 670
done = [r for r in points if int(r['n']) > 0]
assert len(points)==663 and len(done)==641 and sum(int(r['n']) for r in done)==320500
for r in points:
    if int(r['n'])==0:
        assert (r['D'],r['chains'],r['filler'],r['budget'])==('64','4','noise','4096')
        continue
    assert int(r['n'])==500
    assert int(r['r'])==(2*(int(r['D'])+1) if r['arm'] in ('1b','2c') else 0)
    assert 0<=float(r['exact'])<=1
    assert bool(r['choice'])==bool(int(r['shuffled']))
for u in rows('summary'):
    group = [r for r in done if all(r[k]==u[k] for k in ('D','chains','shuffled','arm'))]
    assert len(group)==int(u['rows'])
    if len(group)<int(u['expected']):
        assert not u['exact_pct'] and not u['choice_pct']
    else:
        assert len(group)==int(u['expected'])
        assert abs(100*mean(float(r['exact']) for r in group)-float(u['exact_pct']))<1e-5
        if u['choice_pct']:
            assert abs(100*mean(float(r['choice']) for r in group)-float(u['choice_pct']))<1e-5
paired = rows('paired')
assert len(paired)==46
for u in paired:
    group=[r for r in done if all(r[k]==u[k] for k in ('D','chains','filler','budget','shuffled'))]
    def acc(model):
        a=[r for r in group if r['arm']==model]
        assert sorted(r['seed'] for r in a)==['11','22','33']
        return mean(float(r['exact']) for r in a)
    value=100*(acc('1b')-acc('ctrl'))
    assert abs(value-float(u['delta_pp']))<1e-5
    assert float(u['lo95_pp'])<=value<=float(u['hi95_pp'])
for arm in ('base','ctrl','1b','2c','large'):
    r=[float(p['exact']) for p in done if p['D']=='32' and p['shuffled']=='0' and p['arm']==arm]
    assert len(r)==(12 if arm in ('base','large') else 36)
    print(arm,'D32',round(100*mean(r),2))
for large in (False,True):
    trials=[p for p in rows('performance') if (p['arm']=='large')==large and p['check']=='prefix']
    assert len(trials)==(11 if large else 163)
    assert all(r['enabled']==r['exact_match']=='True' for r in trials)
    print('35B' if large else '2B','median',round(median(float(r['reference_s'])/float(r['trial_s']) for r in trials),2))
assert len([p for p in rows('performance') if p['check']=='pair' and p['enabled']=='False'])==6
print('OK')
