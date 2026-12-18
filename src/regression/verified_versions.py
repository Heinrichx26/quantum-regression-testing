"""Reconcile historical failure examples using same-call version pairs and analytic targets."""
import json
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from inputs import DATA, OUT
from release_pairs import CASES, export, complex_matrix
from angle_sim import FOLDER


NOTES = {'mcrz': 'fix-mcrz-relative-phase', 'inverse': 'fix-parameterized-self-inverse',
         'identity': 'fix-pauli-evo-all-identity', 'sxdg': 'fix-commutative-cancellation-sxdg',
         'phase_run': 'fix-commutative-cancellation-p-u1-2pi-phase',
         'layers': 'fix-16271-basicswap-global-phase', 'router': 'fix-commuting-router-global-phase',
         'dag_roundtrip': 'fix-16166-dag-global-phase'}


def target(name, angle):
    if name == 'mcrz':
        result = np.eye(8, dtype=complex)
        result[3, 3] = np.exp(-.5j * angle)
        result[7, 7] = np.exp(.5j * angle)
        return result
    if name == 'inverse':
        return np.diag(np.exp(1j * angle * np.array([-.5, .5])))
    if name == 'identity':
        return np.eye(2) * np.exp(-1j * angle)
    if name == 'phase_run':
        return np.eye(2)
    qc = QuantumCircuit(2)
    if name == 'sxdg':
        qc.x(1)
        qc.sx(0)
    else:
        qc.h(0)
        qc.cx(0, 1)
        qc.global_phase = angle
    return Operator(qc).data


def same_callback(version, values):
    # Exercise the identical public callback on each released SDK.
    source = """from versions import atomic, qiskit, SparsePauliOp, PauliEvolutionGate, matrix, json, sys
from qiskit.synthesis import LieTrotter
result = []
for x in json.load(sys.stdin):
    op = PauliEvolutionGate(SparsePauliOp(['X'], [x]), time=1.)
    output = LieTrotter(atomic_evolution=atomic).synthesize(op)
    result.append(dict(sdk=qiskit.__version__, value=x, operator=matrix(output)))
print(json.dumps(result))"""
    output = subprocess.check_output([sys.executable, '-c', source, version], cwd=Path(__file__).parent,
                                     input=json.dumps(values).encode())
    rows = json.loads(output)
    assert all(row['sdk'] == version for row in rows)
    return rows


def verify(stage):
    panel = pd.read_csv(OUT / f'release_aligned_{stage}.csv', float_precision='round_trip')
    replay = {key: [] for key in set(v for k in NOTES for v in CASES[k])}
    for name in NOTES:
        for version in CASES[name]:
            replay[version].extend((name, value) for value in panel[panel.program == name].value.unique())
    values = panel[panel.program == 'LieTrotter'].value.unique().tolist()
    with ThreadPoolExecutor(4) as pool:
        outputs = dict(pool.map(export, replay.items()))
        callbacks = list(pool.map(same_callback, ['2.6.2', '2.6.3'], [values, values]))
    for left, right in zip(*callbacks, strict=True):
        np.testing.assert_allclose(complex_matrix(left['operator']), complex_matrix(right['operator']), atol=1e-10)
    (FOLDER / f'callback_{stage}.json').write_text(json.dumps(callbacks, indent=2))
    original = json.loads((FOLDER / f'release_ops_{stage}.json').read_text())
    stored = {(r['family'], r['value'], r['sdk']): r for r in original}
    accepted = panel[panel.program.isin(NOTES)].copy()
    checks = []
    with ZipFile(DATA / 'regression' / 'qiskit_notes.zip') as archive:
        for version, rows in outputs.items():
            for row in rows:
                name, x = row['family'], row['value']
                assert row == stored[name, x, row['sdk']]
                reference = version == CASES[name][1]
                error = abs(complex_matrix(row['operator']) - target(name, x)).max()
                if reference:
                    assert error < 1e-9, (name, x, error)
                note, = [n for n in archive.namelist() if Path(n).name.startswith(NOTES[name])]
                checks.append(dict(program=name, value=x, sdk=row['sdk'], reference=reference,
                                   matrix_error=error, note=note))
    checks = pd.DataFrame(checks)
    assert (checks[~checks.reference].groupby('program').matrix_error.max() > 1e-6).all()
    checks.to_csv(OUT / f'version_checks_{stage}.csv', index=False)
    accepted.to_csv(OUT / f'qiskit_verified_{stage}.csv', index=False)
    print(accepted.groupby('label').agg(n=('after', 'size'), before=('before', 'mean'),
          after=('after', 'mean'), raw=('original_direct', 'mean')).round(5))


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke', 'full')
    verify(sys.argv[1])
