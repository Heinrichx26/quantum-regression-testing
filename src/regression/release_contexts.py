"""Build complete suites from the three stored released-version exports, with replay checks."""
import json
from functools import lru_cache
from simulate import execute, ideal, np
import pandas as pd
from inputs import OUT
from release_pairs import (materialize, context, complex_matrix, no_zeros, detect, local_phase,
                           score, simulate_site, Template, DEVICES, FOLDER)
from pl_releases import context as matrix_context
from cirq_releases import cz_context

SOURCES = {'Qiskit': ('qiskit_verified', 'release_ops'),
           'PennyLane': ('pl_release', 'pl_versions'), 'Cirq': ('cirq_release', 'cirq_versions')}


def panels(stage):
    for package, (table, _) in SOURCES.items():
        data = pd.read_csv(OUT / f'{table}_{stage}.csv', float_precision='round_trip')
        if package == 'Cirq':
            data = data.rename(columns={'context_flag': 'controlled'})
        assert not data.duplicated(['program','value','controlled','basis']).any()
        for name, group in data.groupby('program'):
            yield package, name, stage, group.reset_index(drop=True)


@lru_cache(None)
def exports(package, stage):
    filename = SOURCES[package][1]
    data = json.loads((FOLDER / f'{filename}_{stage}.json').read_text())
    if package == 'Qiskit':
        return {(r['family'], r['value'], r['sdk']): r for r in data}
    if package == 'PennyLane':
        data = [r for batch in data for r in batch]
    return {(r['program'], r['value'], r['version']): r for r in data}


def circuit_pair(package, stage, row):
    table = exports(package, stage)
    versions = [table[row.program, row.value, v] for v in (row.reference, row.wrong)]
    if package == 'Qiskit':
        return [context(materialize(r, row.controlled), row.program, row.basis) for r in versions]
    build = cz_context if row.program == 'cz_shift' else matrix_context
    return [build(complex_matrix(r['actual']), row.controlled, row.basis) for r in versions]


def distributions(package, stage, row):
    pair = circuit_pair(package, stage, row)
    direct_tv = abs(ideal(pair[0]) - ideal(pair[1])).sum() / 2
    assert abs(direct_tv - row.tv) < 1e-9
    plan = detect(*pair) or detect(*map(no_zeros, pair)) or local_phase(*pair)
    use = plan is not None and 0 < plan.settings()[0] < 1
    assert use == (row.route != 'direct')
    key = row.program, row.value, row.controlled, row.basis
    if use:
        template = Template('release', row.program, [plan.circuit], {'pair':(plan.start, plan.stop)}, plan.occurrences)
        info, data = next(simulate_site(row.program, template))
        assert info['tested'] == 1 and abs(info['tv'] - row.tv) < 1e-8
        arms = {m: {d: data[m+'_'+d] for d in DEVICES} for m in ('direct', 'probe')}
    else:
        direct = {d: execute(pair, d, False)[0][:, None] for d in DEVICES}
        arms = dict(direct=direct, probe=direct)
    for mode, alarm, shots in [('direct',row.before,row.shots_before), ('probe',row.after,row.shots_after)]:
        replay = score(arms[mode], (*key, mode) if use else key, 32 if stage == 'smoke' else 128)
        np.testing.assert_allclose(replay, [alarm, shots], rtol=0, atol=1e-9)
    return arms


def concatenate(contexts, mode, indices):
    width = max(contexts[i][mode][DEVICES[0]].shape[-1] for i in indices)
    combined = {}
    for device in DEVICES:
        matrix = np.zeros((2, len(indices), width))
        for j, i in enumerate(indices):
            prob = contexts[i][mode][device][:, 0]
            matrix[:, j, :prob.shape[-1]] = prob
        combined[device] = matrix
    return combined
