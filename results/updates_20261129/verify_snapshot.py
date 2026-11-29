"""Verify exported tables under a CPU scheduler allocation; Python stdlib only."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
T95 = {2: 12.706204736432095, 3: 4.302652729696142, 4: 3.182446305284263, 5: 2.7764451051977987}

def rows(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))

def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-8), (actual, expected)

def grouped(records, keys):
    out = defaultdict(list)
    for record in records:
        out[tuple(record[k] for k in keys)].append(record)
    return out

def aggregate_check(detail_name, aggregate_name, keys, measures, count_key='seeds'):
    groups = grouped(rows(detail_name), keys)
    for aggregate in rows(aggregate_name):
        detail = groups.pop(tuple(aggregate[k] for k in keys))
        assert len({r['seed'] for r in detail}) == len(detail) == int(aggregate[count_key])
        for source, mean_key, sd_key in measures:
            values = [float(r[source]) for r in detail]
            close(aggregate[mean_key], statistics.mean(values))
            if len(values) > 1:
                close(aggregate[sd_key], statistics.stdev(values))
    assert not groups

def main():
    manifest = json.loads((BASE / 'manifest.json').read_text())
    snapshot = json.loads((BASE / 'snapshot.json').read_text())
    for name, expected in manifest['files'].items():
        raw = (ROOT / name).read_bytes()
        assert len(raw) == expected['bytes'], name
        assert hashlib.sha256(raw).hexdigest() == expected['sha256'], name

    run_rows = rows('runs.csv')
    complete = [r for r in run_rows if r['status'] == 'completed' and int(r['step']) == 30000]
    completed_count = snapshot['completed_main_trainings']
    diagnostic_count = snapshot['completed_conditional_diagnostics']
    assert len(complete) == completed_count
    assert len(run_rows) == completed_count + diagnostic_count
    assert len(rows('text_diagnostics.csv')) == diagnostic_count
    pending = rows('remaining_trainings.csv')
    assert len(pending) == len({r['training_id'] for r in pending}) == snapshot['remaining_main_trainings']
    assert completed_count + len(pending) == snapshot['planned_main_trainings'] == 117
    assert sum(int(r['completed']) for r in rows('queue_progress.csv')) == completed_count
    assert sum(int(r['planned']) for r in rows('queue_progress.csv')) == 117

    aggregate_check('new_controls_per_seed.csv', 'new_controls_aggregate.csv', ['task', 'method'],
                    [('value_pct', 'mean_pct', 'sample_sd_pct')])
    detail = rows('new_controls_per_seed.csv')
    lookup = {(r['task'], r['method'], r['seed']): float(r['value_pct']) for r in detail}
    for r in rows('new_paired_seed_differences.csv'):
        seeds = {x['seed'] for x in detail if x['task'] == r['task'] and x['method'] == 'learned'}
        values = [lookup[(r['task'], 'learned', s)] - lookup[(r['task'], 'uniform_trained', s)] for s in seeds]
        assert len(values) == int(r['seeds']) == 5
        mean = statistics.mean(values)
        half = T95[5] * statistics.stdev(values) / math.sqrt(5)
        close(r['learned_minus_uniform_pp'], mean)
        close(r['seed_t_lower95_pp'], mean-half)
        close(r['seed_t_upper95_pp'], mean+half)

    keys = ['task', 'first', 'second', 'size', 'length_bin']
    pairs = grouped(rows('additional_paired_per_seed.csv'), keys)
    for r in rows('additional_paired_seed_intervals.csv'):
        items = pairs.pop(tuple(r[k] for k in keys))
        for x in items:
            close(x['shared_id_fraction'], 1)
            close(x['delta_pp'], lookup[(x['task'], x['first'], x['seed'])] - lookup[(x['task'], x['second'], x['seed'])])
        values = [float(x['delta_pp']) for x in items]
        n = len(values)
        assert n == int(r['seeds_with_defined_metric']) == len({x['seed'] for x in items})
        mean = statistics.mean(values)
        half = T95[n] * statistics.stdev(values) / math.sqrt(n)
        close(r['mean_delta_pp'], mean)
        close(r['sample_sd_pp'], statistics.stdev(values))
        close(r['seed_t_lower95_pp'], mean-half)
        close(r['seed_t_upper95_pp'], mean+half)
    assert not pairs

    measures = [(k, k+'_mean', k+'_sample_sd') for k in
                ['both_correct_pct', 'R_then_S_pct', 'S_then_R_pct', 'same_prediction_pct']]
    aggregate_check('text_order_per_seed.csv', 'text_order_aggregate.csv', ['method'], measures)
    text = rows('text_order_per_seed.csv')
    assert len(text) == 12
    assert {r['seed'] for r in text} == {'11', '23', '37'}
    assert all(int(r['contexts']) == 2000 and float(r['both_correct_pct']) == 0 for r in text)
    assert all(float(r['collapsed_both_correct_pct']) == 0 for r in text)

    keys = ['family', 'model', 'rule', 'r', 'split', 'n', 'ell', 'variant']
    measures = [(k, k+'_mean', k+'_sample_sd') for k in
                ['balanced_accuracy', 'both_queries_correct', 'positive_logit_difference_fraction', 'same_binary_answer_fraction']]
    aggregate_check('matched_l48_per_seed.csv', 'matched_l48_aggregate.csv', keys, measures)
    assert all(r['n'] == '128' and r['ell'] == '48' and r['r'] == '32' for r in rows('matched_l48_per_seed.csv'))
    close(sum(math.comb(12, k) for k in range(3, 13))/4095, Fraction(103, 105))
    close(math.comb(12, 3)/4095, Fraction(44, 819))

    print(json.dumps({'status': 'verified', 'hashed_files': len(manifest['files']),
                      'main_trainings': completed_count, 'diagnostics': diagnostic_count, 'remaining': len(pending),
                      'checks': ['file hashes', 'queue counts', 'per-seed means and sample SD',
                                 'paired same-seed differences and t intervals',
                                 'text test aggregates', 'matched stress aggregates', 'binomial arithmetic']}))

if __name__ == '__main__':
    main()
