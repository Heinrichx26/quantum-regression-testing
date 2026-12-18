"""Use the released QDoctor mutator, rotation library, and demonstration JSD oracle."""
from pathlib import Path
import socket
import sys
import numpy as np

ROOT = Path(__file__).parent / 'vendor' / 'q_doctor'
REVISION = '8fdfd27cd43f42d32c0c22d9b9602701934d34e4'
# The upstream base module imports this unused Linux socket constant on Windows.
if not hasattr(socket, 'TIPC_MEDIUM_IMPORTANCE'):
    socket.TIPC_MEDIUM_IMPORTANCE = 1
sys.path.insert(0, str(ROOT / 'examples'))
from run_doctor_q_framework import build_mutator, THRESHOLD_JSD
from doctor_q_bell_phase_example import compose_case
from qmutest.core.oracle.measure.defaults import default_rotate_measure_library


def suite(left, right, seed):
    mutator = build_mutator(seed=seed, return_counts=True, observe_mode='shots')
    mutator.measure_lib = default_rotate_measure_library(seed=seed)
    mutator.shots = 1024
    cases = [mutator.generate(left, right, t=t) for t in range(5)]
    assert len({case.qc_measure.name if case.qc_measure else 'Z' for case in cases}) == 5
    return cases


def wrap(case, body):
    circuit = compose_case(case, body.remove_final_measurements(inplace=False))
    circuit.measure_all()
    return circuit


def oracle(case, a, b):
    def mapping(vector):
        return {format(i, f'0{case.qc_in.num_qubits}b'): float(x) for i, x in enumerate(vector) if x > 0}
    result = case.oracle_fn(mapping(a), mapping(b))
    assert result['killed'] == (result['score'] > THRESHOLD_JSD)
    return result['score']


def scores(cases, a, b):
    # Batch repeated finite-shot vectors. Check each basis against the upstream callable.
    p, q = [np.clip(x / x.sum(axis=-1, keepdims=True), 1e-12, 1.) for x in (a, b)]
    p /= p.sum(axis=-1, keepdims=True)
    q /= q.sum(axis=-1, keepdims=True)
    mid = (p + q) / 2
    values = .5 * (p * np.log2(p / mid) + q * np.log2(q / mid)).sum(-1)
    check = [oracle(c, x, y) for c, x, y in zip(cases, a[0], b[0], strict=True)]
    np.testing.assert_allclose(values[0], check, atol=2e-10, rtol=0)
    return values.max(axis=1)
