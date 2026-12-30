"""Check the December 30 snapshot with Python 3.9+ using only the standard library."""
import csv
import io
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
archive = HERE / 'REPORT_20261230_RU_tables.zip'
if not __debug__:
    raise RuntimeError("Run without -O so validation checks remain enabled.")
if archive.exists():
    bundle = zipfile.ZipFile(archive)
    assert bundle.testzip() is None

def read(name):
    rel = 'measurements/' + name
    return bundle.read(rel) if archive.exists() else (HERE / rel).read_bytes()

def rows(name):
    return list(csv.DictReader(io.StringIO(read(name + '.csv').decode('utf-8-sig'))))

def pick(data, **match):
    return [x for x in data if all(x[k] == str(v) for k, v in match.items())]

def score(data, metric='accuracy'):
    assert sorted(x['seed'] for x in data) == ['11', '22', '33']
    return statistics.mean(float(x[metric]) for x in data)

def ordered(data):
    return sorted(data, key=lambda x: int(x['seed']))

def paired(a, b):
    score(a)
    score(b)
    assert [r['sha256'] for r in ordered(a)] == [r['sha256'] for r in ordered(b)]
    delta = [100 * (float(x['accuracy']) - float(y['accuracy']))
             for x, y in zip(ordered(a), ordered(b))]
    half = 4.302653 * statistics.stdev(delta) / math.sqrt(3)
    mid = statistics.mean(delta)
    return mid, mid - half, mid + half

def aligned(data, keys, field):
    groups = defaultdict(set)
    for r in data:
        groups[tuple(r[k] for k in keys)].add(r[field])
    assert all(len(s) == 1 for s in groups.values())
    return len(groups)

v1, v2 = rows('R1_seed'), rows('R2_seed')
assert len(v1) == 852 and len(v2) == 690
assert aligned(v1 + v2, ('seed', 'D', 'shuffle'), 'sha256') == 36
assert all(x['n'] == '256' for x in v1 + v2)
for rec in rows('R1_paired'):
    arm, ref = rec['contrast'].split(' vs ')
    interval = paired(pick(v1, arm=arm, D=32, shuffle=0, r=64),
                      pick(v1, arm=ref, D=32, shuffle=0, r=0 if ref=='ctrl' else 64))
    assert all(abs(i - float(rec[k])) < 1e-5
               for k, i in zip(('mean','lower','upper'), interval))
    print('D32', rec['contrast'], [round(v, 2) for v in interval])
for depth, expected in [(32, 99.61), (64, 98.60)]:
    v = score(pick(v1, arm='1b', D=depth, shuffle=0, r=2*depth))
    assert round(v*100, 2) == expected

mass = rows('R2_mass')
assert len(mass) == 2160
for x in mass:
    r, d = int(x['r']), int(x['D'])
    tail = sum(math.comb(r,k) for k in range(d+1,r+1))/(2**r - 1)
    assert math.isclose(tail, float(x['tail']), abs_tol=1e-10)
    assert abs(float(x['color']) - tail - float(x['gap'])) < 1e-10
assert round(100 * statistics.mean(abs(float(x['gap'])) for x in mass), 2) == 32.31
kin = rows('R3_seed')
assert len(kin) == 168 and {r['split'] for r in kin} == {'open'}
assert aligned(kin, ('seed', 'depth', 'order'), 'hash') == 24
for arm, expected in [('ov', [7.94, 11.98]), ('lora', [15.23, 13.93])]:
    assert [round(100*statistics.mean(float(x['pair']) for x in pick(kin,mode=arm,depth=d)),2)
            for d in (3,4)] == expected

gates = rows('R4_seed')
assert len(gates) == 96
passed = []
for arm in ('1a', '2c'):
    for mode in ('all','last','name','question','gate'):
        for r in (32,64,96):
            v = pick(gates, arm=arm, mode=mode, r=r)
            if (score(v, 'd32_0') >= 0.95 and score(v, 'wiki_change') <= 3
                    and score(v, 'fine_eval_change') <= 3):
                passed.append((arm, mode, r))
assert passed == [('2c','question',64), ('2c','question',96)]
print('R4', passed)

selection = rows('R50_seed')
locked = json.loads(read('sharp.json'))
assert len(selection) == 45
for arm in locked:
    modes = ['top1', '2', '4']
    assert max(modes, key=lambda t:score(pick(selection,arm=arm,sharp=t))) == locked[arm]
long = rows('R5_seed')
assert len(long) == 2843 and sum(x['reuse']=='R1' for x in long)==60
aligned(long, ('seed','L','C','D','shuffle','dist'), 'sha256')
for c, expected in [(4,97.53), (8,57.29), (16,37.50)]:
    g = pick(long, arm='1b', L=128, C=c, D=128, dist=0, shuffle=0, r=256)
    alt, plain = pick(g, sharp=locked['1b']), pick(g, sharp='plain')
    assert round(100*score(alt),2) == expected
    print('D128', c, 'chains, paired difference and 95% CI',
          [round(v,2) for v in paired(alt,plain)])
assert len(read('R5_steps.csv').splitlines()) == 1 + sum(2*(int(x['D'])+1) for x in long)
print('OK')
