"""Export decomposition results from one Cirq installation per process."""
from pathlib import Path
import json
import sys
import warnings

vendor = Path(__file__).with_name('vendor')
# Use the same NumPy for all three versions, without loading other legacy packages.
sys.path.insert(0, str(vendor / 'v0_23_3'))
import numpy as np
sys.path.pop(0)
version = sys.argv[1]
if version != '1.6.1':
    sys.path.insert(0, str(vendor / {'1.4.1': 'cirq14', '1.5.0': 'cirq15'}[version]))
warnings.filterwarnings('ignore', category=FutureWarning, module='cirq.circuits.circuit_operation')
import cirq


def example(name, x):
    if name == 'cz_shift':
        gate = cirq.ControlledGate(cirq.CZPowGate(exponent=x, global_shift=.3))
        op = gate.on(*cirq.LineQubit.range(3))
        diag = np.ones(8, complex)
        diag[4:] *= np.exp(.3j * np.pi * x)
        diag[7] *= np.exp(1j * np.pi * x)
        return op, np.diag(diag)
    if name == 'matrix_phase':
        matrix = np.exp(1j*x) * np.array([[np.cos(.2), -np.sin(.2)], [np.sin(.2), np.cos(.2)]])
        return cirq.MatrixGate(matrix).on(cirq.LineQubit(0)), matrix
    if name == 'reversed_wires':
        q0, q1 = cirq.LineQubit.range(2)
        matrix = cirq.testing.random_unitary(4, random_state=int(x))
        order = [0, 2, 1, 3]
        return cirq.Circuit(cirq.MatrixGate(matrix).on(q1, q0)), matrix[np.ix_(order, order)]
    raise ValueError(name)


def encode(matrix):
    return [matrix.real.tolist(), matrix.imag.tolist()]


def execute(name, x):
    op, target = example(name, x)
    np.testing.assert_allclose(cirq.unitary(op), target, atol=1e-10, rtol=0)
    record = dict(program=name, value=x, version=cirq.__version__, numpy=np.__version__, target=encode(target))
    try:
        actual = cirq.unitary(cirq.Circuit(cirq.decompose(op)))
    except ValueError as error:
        if name != 'reversed_wires' or 'Coefficient is not unitary' not in str(error):
            raise
        return dict(**record, error=str(error))
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(len(target)), atol=1e-9, rtol=0)
    return dict(**record, actual=encode(actual))


if __name__ == '__main__':
    assert cirq.__version__ == version and np.__version__ == '1.26.4'
    print(json.dumps([execute(*job) for job in json.load(sys.stdin)]))
