"""Compare static and recycled budgets, including blinded equal-arm substitutions."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from suite_budget_study import (CACHE, FOLDER, OUT, sha256, seeds, circuits, restore, plan,
                                compress, np, pd, compare)
from simulate import split, normalize
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from pooled_evidence import paths, share, update, MASS


def check():
    rng = seeds('pooled_check')
    for n in range(1, 7):
        words = rng.integers(0, 6, 2*n)
        total = np.bincount(words, minlength=6)
        a = np.stack([np.bincount(words[list(i)], minlength=6) for i in combinations(range(2*n), n)])
        for magnitude in np.geomspace(.001, 1., 10):
            prior = np.broadcast_to(rng.integers(0, 8, 6), a.shape)
            signal = rng.normal(size=6)*magnitude, rng.dirichlet(np.ones(6))
            wealth = np.exp(update(a, total-a, signal, prior))
            assert np.max(wealth.mean(axis=0)) <= 1.+1e-12
    print('Conditional expectation checked with pooled tilts', flush=True)


@lru_cache(None)
def nominal():
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(.012,2), ['cx'])
    noise.add_all_qubit_quantum_error(depolarizing_error(.0004,1), ['sx','x'])
    return AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1)


def forecast(mapped, path, scale):
    center = (path.start+path.stop)/2
    delta = path.stop-path.start
    epsilon = .001/max(1., abs(delta).sum())
    body, wires = split(mapped)
    body.save_probabilities(wires)
    batch = [body.assign_parameters(center+t*delta) for t in (-epsilon,epsilon)]
    result = nominal().run(batch,shots=1,seed_simulator=19764).result()
    readout = np.eye(1)
    for _ in wires:
        readout = np.kron(readout, [[.975,.025],[.025,.975]])
    low, high = normalize([result.data(i)['probabilities'] @ readout for i in range(2)])
    return (high-low)/(2*epsilon*scale), (low+high)/2


def terminal(pair, signal, size, repeats, cases, rng):
    a, b = [rng.multinomial(int(size), p, repeats) for p in pair]
    log_odds = update(a, b, signal, np.zeros_like(a))
    return np.exp(np.minimum(log_odds, 50.)) @ MASS >= cases/.05


def run_case(row, left, right, k, repeats):
    path = compress(left, right, plan(left, right))
    file = FOLDER/row.file
    assert sha256(file.read_bytes()).hexdigest() == row.digest
    mapped = restore(file, path, row.device)
    start = perf_counter()
    signal = forecast(mapped, path, row.scale)
    elapsed = perf_counter()-start
    with np.load(CACHE/f'{row.device}_{row.program}_{row.edit}.npz') as saved:
        pair = saved['pair']
        direct = saved['direct']
    assert abs(direct[1]-direct[0]-row.scale*(pair[1]-pair[0])).max()<1e-8
    outcome = []
    for mode, table in [('real',pair), ('sham',pair[[0,0]])]:
        key = ('pooled',row.device,row.program,row.edit,mode)
        first, last = paths(table, signal, k, repeats, seeds(*key,'path'), row.info>1e-12)
        fixed = terminal(table, signal, 1024, repeats, k, seeds(*key,1024))
        static = terminal(table, signal, row.n, repeats, k, seeds(*key,row.n))
        outcome.append(np.stack([first, last, fixed, static]))
    return np.stack(outcome), elapsed


def simulate(task):
    (device,draw), group, repeats = task
    group = group.reset_index(drop=True)
    output = {}
    for (family,width,program), part in group.groupby(['family','width','program']):
        pairs = {name:(a,b) for name,a,b in circuits((family,width,draw))}
        for row in part.itertuples():
            output[row.Index] = run_case(row, *pairs[row.edit], len(group), repeats)
    real, sham = np.stack([output[i][0] for i in group.index], axis=-1)
    columns = ['device','draw','family','width','program','edit','label','cx','ops']
    group['seconds'] = [output[i][1] for i in group.index]
    eligible = group['info'].to_numpy() > 1e-12
    costs = np.column_stack([np.ones(len(group),int),group.cx,group.ops])
    budget = 2048 * costs.sum(axis=0)
    assert (2*group.n.to_numpy() @ costs <= budget).all()
    # Randomly replace a quarter of the two-arm comparisons with blind reruns,
    # keeping the predictor, code, gate counts and all scheduling inputs intact.
    shuffled = seeds('blind_reruns',device,draw).random((repeats,len(group))) < .25
    rows, log = [], []
    for mode, mask in [('mixed',np.zeros_like(shuffled)), ('blind',shuffled), ('null',np.ones_like(shuffled))]:
        first, last, fixed, static = np.where(mask, sham, real)
        initial, final, used = share(first, last, eligible, costs)
        assert not (initial & eligible & ~final).any()
        actual = 2*(used@costs)
        assert (actual <= budget).all()
        null = mask | (group.label.to_numpy()=='same_output')
        decisions = dict(fixed=fixed, static=static, initial=initial, final=final)
        usage = pd.DataFrame(dict(device=device,draw=draw,mode=mode,repeat=np.arange(repeats),
                                  shots=actual[:,0],cx=actual[:,1],gates=actual[:,2],
                                  shot_limit=budget[0],cx_limit=budget[1],gate_limit=budget[2],
                                  blind_active=(mask & eligible).sum(1)))
        for method, test in decisions.items():
            usage[method+'_any_false'] = (test.astype(bool) & null).any(axis=1).astype(int)
        log.append(usage)
        for rerun, member in [(False,~mask), (True,mask)]:
            if not member.any():
                continue
            block = group[columns+['seconds']].copy()
            block['mode'] = mode
            block['rerun'] = rerun
            block['eligible'] = eligible
            block['trials'] = member.sum(0)
            assert (block.trials > 0).all()
            for name, values in dict(**decisions,shots=2*used).items():
                block[name] = (values*member).sum(0)/block.trials
            rows.append(block)
    return pd.concat(rows), pd.concat(log)


def effects(table):
    for (device,mode), frame in table.groupby(['device','mode']):
        for (label,rerun), panel in frame.groupby(['label','rerun']):
            data = panel.assign(program=panel.draw.astype(str))
            for method in ['fixed','static','initial']:
                yield dict(device=device,mode=mode,label=label,rerun=rerun,method=method,
                           **compare(data,method,'final'))


def freeze(source, repeats):
    files = [Path(__file__), Path(__file__).with_name('pooled_evidence.py'),
             FOLDER/'sequential_protocol.json', source]
    spec = dict(repeats=repeats,primary='Mixed suites. Per-batch Bonferroni 5%, conditional pooled odds, '
                'sequential versus fixed terminal and static allocations, whole-draw bootstrap.',
                stress='Blinded equal-arm substitution at .25 independently per case per repetition, plus all-null.',
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/'pooled_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text()) == spec
    else:
        lock.write_text(json.dumps(spec, indent=2))


def run(stage):
    check()
    source = OUT/f'batch_{stage}.csv'
    active = pd.read_csv(source).query('settings>0')
    repeats = 64 if stage=='smoke' else 256
    if stage=='full':
        freeze(source, repeats)
    jobs = [(key,g,repeats) for key,g in active.groupby(['device','draw'])]
    start = perf_counter()
    data, records = [], []
    with ProcessPoolExecutor(min(5, len(jobs), max(1,(os.cpu_count() or 4)//4))) as pool:
        for i,(group,log) in enumerate(pool.map(simulate,jobs),1):
            data.append(group)
            records.append(log)
            print(i, len(jobs), round(perf_counter()-start,1), flush=True)
    table = pd.concat(data, ignore_index=True)
    usage = pd.concat(records, ignore_index=True)
    result = pd.DataFrame(effects(table))
    table.to_csv(OUT/f'pooled_{stage}.csv', index=False)
    result.to_csv(OUT/f'pooled_effects_{stage}.csv', index=False)
    usage.to_csv(OUT/f'pooled_usage_{stage}.csv', index=False)
    changed = table.query('label=="changed" & ~rerun')
    print(changed.groupby(['device','mode'])[['fixed','static','initial','final','shots']].mean().round(6))
    print(usage.groupby(['device','mode'])[['final_any_false','shots','cx','gates','blind_active']].mean().round(6))
    print(changed.query('mode=="mixed"').nsmallest(7,'final')[['program','edit','fixed','static','final','shots']].to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
