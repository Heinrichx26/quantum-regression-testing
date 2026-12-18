"""Assess evidence combinations at a common development-set rejection rate."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import comb
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from angle_study import programs
from angle_trials import events, DEVICES, streams, seeds, FOLDER
from input_tests import confirmation
from pauli_search import scores
from inputs import OUT, sha256


def statistics(p, rng):
    # Higher scores indicate stronger evidence. Preserve all original randomizations.
    k = p.shape[1]
    j = np.arange(1, k+1)
    logs = -np.log(p)
    cauchy = np.mean(1/np.tan(.1*np.pi*p), axis=1)
    yield 'truncated_cauchy', -np.arctan2(1., cauchy)/(.1*np.pi)
    yield 'mean_e', logsumexp(.5*logs, axis=1) - np.log(2*k)
    shuffled = rng.permuted(logs, axis=1)
    best = np.zeros(len(p))
    for n in j:
        top = np.sort(shuffled[:, :n], axis=1)[:, ::-1]
        best = np.maximum(best, ((np.cumsum(top, axis=1)-n)/j[:n]).max(1))
    yield 'exchangeable_geometric', best
    ordered = np.sort(p, axis=1)
    simes = np.minimum(1., (ordered*k/j).min(1))
    correction = sum(comb(k,i)*(i/k)**i * simes**(i-1) for i in range(2,k+1))
    yield 'simes_bound', -simes*(1+correction)
    counts = rng.multinomial(4095, np.diff(ordered, axis=1, prepend=0., append=1.))
    conformal = (1+np.cumsum(counts[:, :-1], axis=1))/4096
    yield 'conformal_root', -(conformal*k/j).min(1)


def evaluate(job):
    stage, name, development = job
    rows = []
    for meta, data in events(stage, name):
        n = meta['tested']
        if not n:
            continue
        for mode in (['sham'] if development else ['direct', 'probe']):
            pairs = {d: data['probe_'+d][[0,0]] if development else data[mode+'_'+d] for d in DEVICES}
            seed = ('angle', name, meta['site'], meta['edit'], mode, 'switch')
            repetitions = 32 if stage == 'pilot' else 128
            batches = list(streams(pairs, np.arange(n), seeds('draw', *seed), repetitions,
                                   [(d,d) for d in DEVICES]))
            rng = seeds('baseline', *seed)
            p = confirmation(batches, rng)
            search = scores(batches, rng)
            for method, score in [*statistics(p, rng), ('qops_matched', search)]:
                rows.append(dict(program=name, site=meta['site'], edit=meta['edit'], tested=n,
                                 label=meta['label'], mode=mode, method=method, score=score))
    return rows


def collect(pool, stage, development):
    jobs = [(stage, name, development) for name in programs(stage) if name.startswith('P')]
    return pd.DataFrame(row for batch in pool.map(evaluate, jobs) for row in batch)


def run(stage):
    smoke = stage == 'smoke'
    dev, panel = ('pilot', 'pilot') if smoke else ('development', 'confirm')
    for name in (dev, panel):
        for r in json.loads((OUT / f'angle_{name}_manifest.json').read_text()):
            if r['program'].startswith('P'):
                path = FOLDER / f"{name}_{r['program']}.npz"
                assert r['sha256'] == sha256(path.read_bytes()).hexdigest()
    if not smoke:
        assert set(programs(dev)).isdisjoint(programs(panel))
        files = ['calibrated_rules', 'pauli_search', 'input_tests', 'paired', 'angle_trials']
        plan = dict(development=dev, panel=panel, target=.05, strata='method and active inputs',
                    controls='Development reruns, test equal-output edits conditional on active inputs.',
                    sha256={f:sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest() for f in files})
        lock = FOLDER / 'calibration_protocol.json'
        if lock.exists():
            assert json.loads(lock.read_text()) == plan
        else:
            lock.write_text(json.dumps(plan, indent=2))
    with ProcessPoolExecutor(min(5, max(1, (os.cpu_count() or 4)//4))) as pool:
        null = collect(pool, dev, True)
        limits = null.groupby(['method', 'tested']).score.apply(
            lambda s: np.quantile(np.concatenate(s.to_list()), .95, method='higher'))
        limits.to_csv(OUT / f'calibration_thresholds_{stage}.csv', header=['threshold'])
        frame = collect(pool, panel, False)
    original = pd.read_csv(OUT / f'angle_{panel}_comparators.csv').query('tested>0 & mode!="sham"')
    keys = ['program','site','edit','tested','label','mode','method']
    frame = frame.merge(original[keys+['alarm','threshold']], on=keys, how='outer', validate='one_to_one')
    assert not frame.isna().any().any()
    def raw(r):
        if r.method in ('mean_e','exchangeable_geometric'):
            return (r.score >= np.log(20.)).mean()
        if r.method == 'qops_matched':
            return (r.score > r.threshold).mean()
        if r.method == 'conformal_root':
            return (r.score >= -.05).mean()
        return (r.score > -.05).mean()
    np.testing.assert_array_equal(frame.alarm, [raw(r) for r in frame.itertuples()])
    frame['cutoff'] = [limits[r.method, r.tested] for r in frame.itertuples()]
    frame['calibrated'] = [(r.score > r.cutoff).mean() for r in frame.itertuples()]
    frame.drop(columns='score').to_csv(OUT / f'calibrated_{stage}.csv', index=False)
    print(frame.groupby(['method','mode','label']).calibrated.mean().unstack([1,2]).round(4))


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
