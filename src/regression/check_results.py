"""Recalculate the main paper results from the observations using only Python."""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path


TABLES = Path(__file__).resolve().parents[2] / 'results/regression/release_catalog'


def rows(name):
    reader = gzip.open if name.endswith('.gz') else open
    with reader(TABLES / name, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def check(label, measured, expected):
    if measured != expected:
        raise ValueError(f'{label} = {measured} (paper reports {expected})')
    print(f'{label} = {measured}')


def caller_outputs():
    repairs = set()
    by_bits = {2: {}, 3: {}, 5: {}}
    for row in rows('caller_report_full.csv'):
        if row['panel'] == 'fresh_full':
            continue
        repairs.add((row['package'], row['fix']))
        if row['scalar_change'] == 'True' and row['outcome'] != 'tie':
            key = (row['package'], row['fix'], row['argument'], row['input'])
            by_bits[int(row['precision'])][key] = row
    check('Historical repairs', len(repairs), 19)
    eligible = by_bits[3].values()
    changes = sum(row['outcome'] == 'changed' for row in eligible)
    check('Three-bit changes among inputs with unique modes', f'{changes}/{len(eligible)}', '181/327')
    shared = by_bits[2].keys() & by_bits[3].keys() & by_bits[5].keys()
    check('Matched inputs', len(shared), 303)
    for bits, changed, displaced in [(3, 158, 158), (5, 233, 125)]:
        panel = [by_bits[bits][key] for key in shared]
        check(f'{bits}-bit code changes', sum(r['outcome'] == 'changed' for r in panel), changed)
        check(f'{bits}-bit shifts of at least 1/8 turn', sum(float(r['turns']) >= 1/8 for r in panel), displaced)


def recovery():
    direct, reflected = Counter(), Counter()
    groups = {('direct', 'fixed'): direct, ('reflected', 'adaptive'): reflected}
    for row in rows('placed_runs_full.csv.gz'):
        if row['panel'] != 'full' or row['n'] != '32' or row['mode'] != 'released' or row['merged'] != 'True':
            continue
        group = groups.get((row['branch'], row['policy']))
        if group is not None:
            group['trials'] += 1
            group['hit'] += int(row['hits']) > 0
            group['exact'] += row['hits'] == row['changed'] and row['false'] == '0'
            group['shots'] += int(row['shots'])
    check('Suite trials per policy', (direct['trials'], reflected['trials']), (17920, 17920))
    check('Direct detection', format(direct['hit'] / direct['trials'], '.2%'), '99.77%')
    check('Direct exact recovery', format(direct['exact'] / direct['trials'], '.2%'), '20.05%')
    check('Adaptive exact recovery', format(reflected['exact'] / reflected['trials'], '.2%'), '98.14%')
    check('Shots saved', format(1 - reflected['shots'] / direct['shots'], '.2%'), '81.96%')


def histogram_reuse():
    totals = defaultdict(Counter)
    for row in rows('reuse_full.csv'):
        if row['panel'] != 'fresh_full' and row['budget'] == '2048':
            for key in ['unique', 'certified', 'certified_flip', 'shots']:
                totals[row['method']][key] += int(row[key])
    cache = totals['cache']
    pooled = totals['same_cost']
    check('Equal shot cost', cache['shots'] == pooled['shots'], True)
    check('Exact cache coverage', format(cache['certified'] / cache['unique'], '.2%'), '94.14%')
    check('Pooled coverage', format(pooled['certified'] / pooled['unique'], '.2%'), '97.89%')
    check('Additional certified changes', pooled['certified_flip'] - cache['certified_flip'], 2899)


if __name__ == '__main__':
    caller_outputs()
    recovery()
    histogram_reuse()
