"""Reproduce Cirq changes, accounting separately for failures before measurement."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
import numpy as np
from inputs import OUT, QuantumCircuit, sha256
from angle_sim import FOLDER
from release_pairs import complex_matrix, compare
from pl_releases import context


CHANGES = {'cz_shift': ('#7071', '1.4.1', '1.5.0'),
           'matrix_phase': ('#7118', '1.4.1', '1.5.0'),
           'reversed_wires': ('#7482', '1.5.0', '1.6.1')}


def export(task):
    version, jobs = task
    entry = Path(__file__).with_name('cirq_export.py')
    records = json.loads(subprocess.check_output([sys.executable, str(entry), version],
                                                 input=json.dumps(jobs).encode()))
    assert [(r['program'], r['value']) for r in records] == jobs
    return records


def cz_context(matrix, target, basis):
    # Cirq's first wire is the most significant bit in the exported matrix.
    circuit = QuantumCircuit(3)
    circuit.h(2)
    if target:
        circuit.x(1)
    circuit.unitary(matrix, circuit.qubits)
    if basis == 'Y':
        circuit.sdg(2)
    if basis != 'Z':
        circuit.h(2)
    circuit.measure_all()
    return circuit


def run(stage):
    smoke = stage == 'smoke'
    repeats = 32 if smoke else 128
    levels = dict(cz_shift=[1.2] if smoke else [.01, .05, .1, .3, .6, 1., 1.2],
                  matrix_phase=[.3] if smoke else [.01, .05, .1, .3, .6, np.pi / 2, np.pi],
                  reversed_wires=[0])
    queue = {}
    for name, (pr, old, fixed) in CHANGES.items():
        notes = 'v1.6.0' if fixed == '1.6.1' else 'v1.5.0'
        assert pr in (FOLDER / f'release_{notes}.txt').read_text(encoding='utf8')
        for version in (old, fixed):
            queue.setdefault(version, []).extend((name, x) for x in levels[name])
    if not smoke:
        files = ['cirq_export', 'cirq_releases', 'pl_releases', 'release_pairs', 'local_phase', 'paired']
        plan = dict(changes=CHANGES, levels=levels, repeats=repeats,
                    contexts='CZ both target states, matrix standalone and controlled, XYZ. Exception audit separately.',
                    smoke='Includes the smoke inputs. Shared detection rules from the earlier version study.',
                    sha256={f: sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest() for f in files})
        path = FOLDER / 'cirq_protocol.json'
        if path.exists():
            assert path.read_text() == json.dumps(plan, indent=2)
        else:
            path.write_text(json.dumps(plan, indent=2))
    with ThreadPoolExecutor(3) as pool:
        records = [r for batch in pool.map(export, queue.items()) for r in batch]
    (FOLDER / f'cirq_versions_{stage}.json').write_text(json.dumps(records, indent=2))
    lookup = {(r['program'], r['version'], r['value']): r for r in records}
    rows, audit = [], []
    for name, (pr, old, fixed) in CHANGES.items():
        for x in levels[name]:
            left, right = (lookup[name, v, x] for v in (fixed, old))
            target = complex_matrix(left['target'])
            ref = complex_matrix(left['actual'])
            np.testing.assert_allclose(target, complex_matrix(right['target']), atol=1e-10, rtol=0)
            np.testing.assert_allclose(ref, target, atol=1e-9, rtol=0)
            meta = dict(program=name, fix=pr, value=x, wrong=old, reference=fixed)
            if name == 'reversed_wires':
                assert 'error' in right
                audit.append(dict(**meta, outcome='exception', detail=right['error']))
                continue
            bad = complex_matrix(right['actual'])
            error = abs(bad - target).max()
            audit.append(dict(**meta, outcome='matrix', detail=error))
            build = cz_context if name == 'cz_shift' else context
            for flag in (False, True):
                for basis in 'XYZ':
                    pair = [build(op, flag, basis) for op in (ref, bad)]
                    result = compare(pair, (name, x, flag, basis), repeats, align=True)
                    if name == 'matrix_phase' and not flag:
                        assert result['label'] == 'same_output'
                    rows.append(dict(**meta, context_flag=flag, basis=basis, matrix_error=error, **result))
    data = pd.DataFrame(rows)
    assert len(data) == 6 * (len(levels['cz_shift']) + len(levels['matrix_phase']))
    assert (data.groupby('program').matrix_error.max() > 1e-6).all()
    assert not data.isna().any().any()
    pd.DataFrame(audit).to_csv(OUT / f'cirq_audit_{stage}.csv', index=False)
    data.to_csv(OUT / f'cirq_release_{stage}.csv', index=False)
    print(data.groupby(['program', 'label', 'route']).agg(n=('after', 'size'),
          before=('before', 'mean'), after=('after', 'mean')).round(5))


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke', 'full')
    run(sys.argv[1])
