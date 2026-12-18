"""Replay PennyLane fixes and run the same blind detector used for Qiskit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from inputs import QuantumCircuit, OUT, sha256
from angle_sim import FOLDER
from release_pairs import compare, complex_matrix


RELEASES = ['0.41.1', '0.42.0']
EVIDENCE = {'fusion': 'PR7619', 'product': 'PR7671', 'decomposition': 'PR7244/7270',
            'issue5308': 'PR7340'}


def export(version, jobs):
    path = Path(__file__).with_name('pl_export.py')
    output = subprocess.check_output([sys.executable, str(path), version], input=json.dumps(jobs).encode())
    records = json.loads(output)
    assert [(r['program'], r['value']) for r in records] == jobs
    return records


def context(matrix, controlled, basis):
    width = len(matrix).bit_length() - 1
    circuit = QuantumCircuit(width + int(controlled))
    circuit.x(int(controlled))
    if controlled:
        circuit.h(0)
        op = np.eye(2 * len(matrix), dtype=complex)
        op[1::2, 1::2] = matrix
    else:
        op = matrix
    circuit.unitary(op, circuit.qubits)
    if basis == 'Y':
        circuit.sdg(0)
    if basis != 'Z':
        circuit.h(0)
    circuit.measure_all()
    return circuit


def evaluate(records, repeats):
    for old, fixed in zip(*records, strict=True):
        name, value = old['program'], old['value']
        target = complex_matrix(fixed['target'])
        ref, bad = [complex_matrix(r['actual']) for r in (fixed, old)]
        assert np.allclose(target, complex_matrix(old['target']), atol=1e-10, rtol=0)
        assert np.allclose(ref, target, atol=1e-9, rtol=0)
        for controlled in (False, True):
            for basis in 'XYZ':
                pair = [context(op, controlled, basis) for op in (ref, bad)]
                key = name, value, controlled, basis
                result = compare(pair, key, repeats, align=True)
                if name != 'issue5308' and not controlled:
                    assert result['label'] == 'same_output'
                yield dict(program=name, fix=EVIDENCE[name], value=value, controlled=controlled,
                           basis=basis, wrong=old['version'], reference=fixed['version'],
                           matrix_error=abs(bad - target).max(), **result)


def run(stage):
    smoke = stage == 'smoke'
    levels = [.3] if smoke else [.01, .05, .1, .3, .6, np.pi / 2, np.pi]
    jobs = [(name, x) for name in EVIDENCE for x in ([np.pi / 2] if name == 'issue5308' else levels)]
    if not smoke:
        files = ['pl_export', 'pl_releases', 'release_pairs', 'detect_edit', 'local_phase', 'paired']
        plan = dict(versions=RELEASES, changes=EVIDENCE, jobs=jobs, repeats=128,
                    scope='all contexts, controlled and standalone, XYZ on wire 0, matched blocks at 1024',
                    smoke='angle .3 and issue5308 also used in smoke, not an independent holdout',
                    sha256={f: sha256(Path(__file__).with_name(f + '.py').read_bytes()).hexdigest() for f in files})
        # The original run stopped on matrix-valued gate equality. Keep its study design.
        initial = FOLDER / 'pl_release_protocol.json'
        if initial.exists():
            previous = json.loads(initial.read_text())
            assert all(previous[k] == v for k, v in json.loads(json.dumps(plan)).items() if k != 'sha256')
        lock = FOLDER / 'pl_release_protocol_v2.json'
        encoded = json.dumps(plan, indent=2)
        if lock.exists():
            assert lock.read_text() == encoded
        else:
            lock.write_text(encoded)
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(lambda v: export(v, jobs), RELEASES))
    (FOLDER / f'pl_versions_{stage}.json').write_text(json.dumps(records, indent=2))
    frame = pd.DataFrame(evaluate(records, 32 if smoke else 128))
    assert len(frame) == 6 * len(jobs) and not frame.isna().any().any()
    frame.to_csv(OUT / f'pl_release_{stage}.csv', index=False)
    print(frame.groupby(['program', 'label']).agg(cases=('value', 'size'), before=('before', 'mean'),
          after=('after', 'mean'), routed=('route', lambda x: (x != 'direct').sum())).round(4))
    print(frame.groupby('label')[['before', 'after', 'shots_before', 'shots_after']].mean())


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke', 'full')
    run(sys.argv[1])
