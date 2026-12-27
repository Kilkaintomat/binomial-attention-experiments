"""Check the December 23–27 synthesis against the four published snapshots (Python 3.9+)."""
import argparse
import csv
import gzip
import io
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = ('11', '22', '33')
G = ('11', '23', '37', '53', '71')
OUT = io.StringIO()
writer = csv.writer(OUT, lineterminator='\n')
writer.writerow(['source', 'comparison', 'size_or_depth', 'control_pct', 'method_pct',
                 'delta_pp', 'lower95_pp', 'upper95_pp', 'seeds', 'paired_deltas_pp'])


def source(day, name):
    return HERE.parent / ('qwen35_202612' + day) / (name + '.csv')


def read(day, name):
    with source(day, name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def match(data, **kw):
    return [x for x in data if all(x[k] == str(v) for k, v in kw.items())]


def score(data, field, seeds=S, factor=100):
    assert sorted(x['seed'] for x in data) == list(seeds)
    return [factor * float(match(data, seed=s)[0][field]) for s in seeds]


def check(found, expected):
    assert len(found) == len(expected)
    for a, b in zip(found, expected):
        assert abs(a - b) <= 0.005001, (a, b)


def pair(day, name, size, base, test, expected=None):
    assert len(base) == len(test)
    seeds = {3: S, 5: G}[len(base)]
    diffs = [b - a for a, b in zip(base, test)]
    hw = {3: 4.30265273, 5: 2.776445105}[len(seeds)] * st.stdev(diffs) / math.sqrt(len(seeds))
    d = st.mean(diffs)
    result = (st.mean(base), st.mean(test), d, d - hw, d + hw)
    if expected:
        check(result, expected)
    writer.writerow([day, name, size, *[f'{x:.6f}' for x in result],
                     ' '.join(seeds), ' '.join(f'{x:.6f}' for x in diffs)])
    return result


def pooled(a, b):
    return [st.mean(z) for z in zip(a, b)]


def initial():
    for name in ('pairs', 'by_seed', 'base_curves', 'matched'):
        assert source('23', name).read_bytes() == source('26', name).read_bytes()
    data = match(read('23', 'pairs'), order='direct')
    direct = [x for x in data if x['depth'] in ('16', '32')]
    assert all(x['questions'] == '256' for x in direct)
    assert [sum(int(x[k]) for x in direct) for k in ('gain', 'loss')] == [109, 110]
    def vt(field):
        return pooled(*(score(match(direct, depth=d), field, factor=100/256) for d in (16, 32)))
    pair('23', 'L3H7 top1 r16 vs plain', 'D16/32', vt('base_correct'), vt('transfer_correct'),
         (25.26, 25.20, -0.07, -7.85, 7.72))
    noise = read('26', 'noise')
    check([st.mean(score(match(noise, depth=16, s=s), 'accuracy')) for s in (1.0, .98, .95)],
          [81.25, 82.42, 49.35])
    tiny = read('26', 'tiny')
    assert max(float(x['direct']) for x in tiny) == 0.265625


def language():
    day = '26_evening'
    data = read(day, 'vt')
    def arm(prefix, mode='plain', r=1, order='direct'):
        rows = [x for x in match(data, order=order, mode=mode, r=r)
                if x['run'] == prefix + '_' + x['seed']]
        return [score(match(rows, depth=d), 'acc') for d in (16, 32)]
    base, top = arm('1_fresh'), arm('1_fresh', 'top1', 16)
    pair(day, 'top1 r16 vs plain', 'D16/32', pooled(*base), pooled(*top),
         (23.24, 58.01, 34.77, 24.50, 45.04))
    for order in ('direct', 'shuffle'):
        base = arm('4_fresh_base', order=order)
        plus = arm('4_fresh_link_move', 'raw', 64, order)
        for d, a, b in zip((16, 32), base, plus):
            pair(day, 'link_move r64 vs continued LoRA ' + order, 'D'+str(d), a, b)
        pair(day, 'link_move r64 vs continued LoRA ' + order, 'D16/32', pooled(*base), pooled(*plus))
        if order == 'direct':
            check(list(map(st.mean, base+plus)), (26.17, 24.74, 99.87, 99.61))
        else:
            check([st.mean(plus[1])], [27.47])
    ppl = match(read(day, 'ppl'), arm='link_move')
    check([st.mean(100*(float(x[k])/float(x['before'])-1) for x in ppl)
           for k in ('plain', 'raw64')], [2.51, 19.37])
    prev = match(read('27', 'vt_previous'), stage='controls')
    for order in ('direct', 'shuffle'):
        def prev_score(mode):
            return [score(match(prev, mode=mode, r=1 if mode == 'plain' else 96,
                                order=order, depth=d), 'acc') for d in (16, 32)]
        for mode in ('raw', 'top1', 'selected', 'right', 'wrong'):
            val = pair('27', mode+' vs plain '+order, 'D16/32',
                       pooled(*prev_score('plain')), pooled(*prev_score(mode)))
            if mode == 'selected':
                check(val[2:], (43.75, 35.94, 51.56) if order == 'direct' else (3.32, -2.08, 8.72))
    data = read('27', 'vt_d12')
    for a, expected in [('ctrl', (25.07, 79.30, 25.91)), ('1a', (26.04, 99.93, 27.15)),
                        ('1b', (25.98, 99.93, 27.08)), ('1c', (26.43, 94.60, 25.39))]:
        def trial(r, order='direct'):
            return score(match(data, arm=a, order=order, r=r), 'accuracy')
        r = max((16, 32, 64, 96), key=lambda v: st.mean(trial(v)))
        assert r == (16 if a == 'ctrl' else 32)
        check(list(map(st.mean, [trial(0), trial(r), trial(r, 'shuffle')])), expected)
        if a in ('1a', '1b'):
            assert sum(trial(r))*512/100 == 1535


def maze():
    data = read('26', 'maze')
    for mask in ('masked', 'free'):
        def trial(model, r):
            rows = match(data, model=mask+'_'+model, side=8, r=r)
            return score(rows, 'exact')
        pair('26', 'B-lin r16 vs V0 '+mask, 8, trial('V0', 1), trial('B-lin', 16))
    f4 = match(data, model='f4', side=12)
    pair('26', 'F4 r32 vs r16', 12, score(match(f4, r=16), 'exact', G),
         score(match(f4, r=32), 'exact', G), (22, 36.02, 14.02, 7.40, 20.64))
    previous = match(read('26_evening', 'maze'), point='best', group='all')
    def names(group, model='B-lin'):
        return [100*float(match(previous, run='2_reuse_masked_'+model+'_'+s, condition=group)[0]['exact'])
                for s in S]
    pair('26_evening', 'renamed vs original B-lin', 8,
         names('dev8_orig_0_r16'), names('dev8_mix_0_r16'))
    pair('26_evening', 'B-lin r16 vs V0 renamed', 8,
         names('dev8_mix_0_r1', 'V0'), names('dev8_mix_0_r16'))
    data = read('27', 'maze_per_seed')
    for line in match(read('27', 'paired_maze'), metric='solved'):
        side = line['size']
        def values(model, setting):
            return score(match(data, dataset=('validation' if side == '8' else 'confirm') + side, model=model, setting=setting),
                         'solved', G, 1)
        result = pair('27', line['comparison'], side, values('R64-one', line['right_setting']),
                      values(line['comparison'].split()[0], line['left_setting']))
        check(result, [float(line[k]) for k in ('right', 'left', 'mean', 'lower', 'upper')])


def freeze():
    data = match(read('27', 'r64_accuracy'), bucket='all')
    assert all(x['n'] == '256' for x in data)
    with gzip.open(str(source('27', 'r64_attention'))+'.gz', 'rt', encoding='utf-8') as f:
        tv = [x for x in csv.DictReader(f) if x['comparison'] == 'adjacent'
              and x['group'] == 'all' and x['T'] == '128' and x['t1'] in ('3', '32', '64')]
    for side in (8, 12):
        def acc(t, method='native', m=None):
            return score(match(data, size=side, T=t, method=method, m=m or t), 'accuracy', G, 1)
        for t in (64, 128):
            for method in ('freeze', 'transport'):
                assert acc(t, method) == acc(t)
                for m in (1, 2, 3, 4, t//2):
                    pair('27', f'{method} m{m} vs native T{t}', side, acc(t), acc(t, method, m))
        for method in ('native', 'freeze', 'transport'):
            result = pair('27', method+' T128 vs stop64', side, acc(64),
                          acc(128, method, None if method == 'native' else 64))
            print(side, method, 'vs stop64', *(round(x, 4) for x in result))
        def avg_tv(t):
            rows = match(tv, size=side, t1=t)
            assert len(rows) == 20
            return st.mean(float(x['tv']) for x in rows)
        print(side, 'adjacent TV', *(round(avg_tv(t), 4) for t in (3, 32, 64)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate comparisons.csv')
    args = parser.parse_args()
    initial()
    language()
    maze()
    freeze()
    path = HERE / 'comparisons.csv'
    if args.write:
        path.write_bytes(OUT.getvalue().encode('utf-8'))
    assert path.read_text(encoding='utf-8') == OUT.getvalue(), 'comparisons.csv differs'
    print('OK:', len(OUT.getvalue().splitlines()) - 1, 'comparisons')
