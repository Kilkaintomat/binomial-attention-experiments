"""Reproduce the 27 December tables. Run with Python 3.9+ (standard library)."""
import csv
import gzip
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = ('11', '22', '33')
M = ('11', '23', '37', '53', '71')


def rows(name):
    with (HERE / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def mean(data, field):
    return st.mean(float(row[field]) for row in data)


def interval(delta):
    k = {3: 4.30265273, 5: 2.7764451051977987}[len(delta)]
    half = k * st.stdev(delta) / math.sqrt(len(delta))
    m = st.mean(delta)
    return m, m-half, m+half


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-6), (a, b)


def vt():
    runs = rows('vt_runs')
    assert len(runs) == 12 and len(rows('vt_training')) == 612
    for s in S:
        a = {x['arm']: x for x in runs if x['seed'] == s}
        assert set(a) == {'1a', '1b', '1c', 'ctrl'}
        assert len({x['init'] for x in a.values()}) == 1
        assert all(x['steps'] == '500' for x in a.values())
        assert a['ctrl']['stream'] == a['1a']['stream'] == a['1c']['stream'] != a['1b']['stream']
        assert all(x['labelled'] == ('0' if tag == 'ctrl' else '4000') for tag, x in a.items())
    data, edges = rows('vt_d12'), rows('vt_links')
    assert len(data) == 120 and len(edges) == 120 * 26
    for order in ('direct', 'shuffle'):
        assert len({x['hash'] for x in data if x['order'] == order}) == 1
    print('D12, percentages: r / direct off / direct on / shuffled on / all four / hits k=9..12 by layer')
    for arm in ('ctrl', '1a', '1b', '1c'):
        def select(order, r):
            a = [x for x in data if x['arm'] == arm and x['order'] == order and int(x['r']) == r]
            assert sorted(x['seed'] for x in a) == list(S)
            return a
        pick = max((16, 32, 64, 96), key=lambda r: mean(select('direct', r), 'accuracy'))
        assert {int(x['r']) for x in data if x['arm'] == arm and x['chosen'] == '1'} == {pick}
        a = select('direct', pick)
        hits = []
        for l in ('11', '15'):
            h = [x for x in edges if x['arm'] == arm and x['order'] == 'direct' and
                 x['chosen'] == '1' and x['layer'] == l and x['edge'] == 'R-c' and int(x['k']) >= 9]
            assert len(h) == 12
            hits.append(mean(h, 'hit'))
        if arm in ('1a', '1b'):
            close(sum(float(x['accuracy']) * 512 for x in a), 1535)
            close(sum(float(x['all4']) * 128 for x in a), 383)
        values = [mean(select('direct', 0), 'accuracy'), mean(a, 'accuracy'),
                  mean(select('shuffle', pick), 'accuracy'), mean(a, 'all4'), *hits]
        print(arm, pick, *(round(x*100, 4) for x in values))


def earlier():
    a = rows('vt_previous')
    assert len(a) == 334
    grid = [x for x in a if x['stage'] == 'choose' and x['order'] == 'direct' and int(x['r']) >= 66]
    z = max(grid, key=lambda x: (float(x['acc']), -int(x['r']), x['subset'] == 'one',
                                x['operator'] == 'raw', -float(x['alpha'])))
    assert [z['subset'], z['operator'], int(z['r']), float(z['alpha'])] == ['pair', 'top1', 96, 1.]
    a = [x for x in a if x['stage'] == 'controls']
    assert len(a) == 204
    for order in ('direct', 'shuffle'):
        for d in ('16', '32'):
            assert len({x['hash'] for x in a if x['order'] == order and x['depth'] == d}) == 1
        z = {(x['mode'], x['depth'], x['seed']): 100*float(x['acc']) for x in a
             if x['order'] == order and x['r'] in ('1', '96')}
        print('Previous controls', order, 'D16, D32, paired delta against plain, 95% CI')
        for mode in ('plain', 'raw', 'top1', 'selected', 'right', 'left', 'wrong'):
            scores = [st.mean(z[mode, d, s] for s in S) for d in ('16', '32')]
            delta = [st.mean(z[mode, d, s] - z['plain', d, s] for d in ('16', '32')) for s in S]
            print(mode, *(round(t, 3) for t in [*scores, *interval(delta)]))


def maze():
    parity = json.loads((HERE / 'parity_cuda.json').read_text())['seeds']
    assert sorted(parity) == list(M) and not any(v['different_bits'] for v in parity.values())
    a = rows('maze_per_seed')
    by_length = rows('maze_by_length')
    assert len(a) == 530 and len(by_length) == 3180
    key = lambda x: (x['model'], x['dataset'], x['setting'], x['seed'])
    parts = defaultdict(list)
    for x in by_length:
        parts[key(x)].append(x)
    for x in a:
        g = parts[key(x)]
        assert len(g) == 6 and sum(int(i['n']) for i in g) == int(x['n']) == 1000
        close(sum(int(i['n'])*float(i['solved'] or 0) for i in g)/1000, x['solved'])
    paired = rows('paired_maze')
    print('Maze: percentage points and 95% paired CI')
    for row in paired:
        left, _, right, setting = row['comparison'].split()
        size = row['size']
        dataset = ('validation' if size == '8' else 'confirm') + size
        def values(model, k):
            return {x['seed']: float(x[row['metric']]) for x in a if x['dataset'] == dataset
                    and x['model'] == model and x['setting'] == k}
        u, v = values(left, row['left_setting']), values(right, row['right_setting'])
        assert sorted(u) == sorted(v) == list(M)
        close(st.mean(u.values()), row['left'])
        close(st.mean(v.values()), row['right'])
        diffs = [u[s] - v[s] for s in M]
        close(st.median(diffs), row['median'])
        for field, score in zip(('mean', 'lower', 'upper'), interval(diffs)):
            close(row[field], score)
        if row['metric'] == 'solved':
            print(size, left, setting, *(round(t, 3) for t in interval(diffs)))


def stability():
    links = defaultdict(list)
    with gzip.open(HERE/'r64_attention.csv.gz', 'rt', encoding='utf-8') as f:
        for x in csv.DictReader(f):
            if x['comparison'] == 'adjacent' and x['group'] == 'all' and int(x['t1']) >= 3:
                links[x['size'], x['T'], x['seed']].append(x)
    raw = rows('r64_accuracy')
    a = rows('r64_paired')
    assert len(a) == 20 and len(raw) == 780
    for z in a:
        k = (z['size'], z['T'], z['seed'])
        assert len(links[k]) == 4*(int(k[1])-3)
        for f in ('tv', 'hit', 'frobenius'):
            close(z[f], mean(links[k], f))
        t = {x['method']+'_'+x['m']: x['accuracy'] for x in raw if x['bucket'] == 'all'
             and (x['size'], x['T'], x['seed']) == k}
        for f in ('freeze_2', 'freeze_3', 'transport_2', 'transport_3'):
            close(z[f], t[f])
        for method in ('native', 'freeze', 'transport'):
            close(z['native'], t[method+'_'+z['T']])
    print('R64: side, T, TV, hit, native, freeze 2/3, transport 2/3')
    for size in ('8', '12'):
        for T in ('64', '128'):
            subset = [x for x in a if x['size'] == size and x['T'] == T]
            assert sorted(x['seed'] for x in subset) == list(M)
            print(size, T, *(round(mean(subset, f), 5) for f in
                             ('tv', 'hit', 'native', 'freeze_2', 'freeze_3', 'transport_2', 'transport_3')))


if __name__ == '__main__':
    vt()
    earlier()
    maze()
    stability()
    print('OK')
