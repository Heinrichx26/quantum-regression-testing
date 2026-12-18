"""Extract unitary outputs from two isolated PennyLane releases using identical calls."""
import json
from pathlib import Path
import sys
import numpy as np

# The NumPy interface works independently of the optional JAX integration.
sys.modules['jax'] = None
version = sys.argv[1]
folders = {'0.41.1': 'pl041', '0.42.0': 'pl042'}
sys.path.insert(0, str(Path(__file__).parent / 'vendor' / folders[version]))
import pennylane as qml


def operations(ops, wires):
    return qml.matrix(qml.tape.QuantumScript(ops), wire_order=range(wires))


def example(name, angle):
    if name == 'fusion':
        ops = [qml.PhaseShift(angle, 0), qml.RX(.63, 0)]
        tape = qml.tape.QuantumScript(ops)
        transformed = qml.transforms.single_qubit_fusion(tape)[0][0]
        return operations(ops, 1), qml.matrix(transformed, wire_order=[0])
    if name == 'product':
        op = qml.prod(qml.X(0), qml.Y(0), qml.Z(0), qml.RY(angle, 1))
        return tuple(qml.matrix(p, wire_order=[0, 1]) for p in (op, op.simplify()))
    if name == 'decomposition':
        target = np.kron(qml.RY.compute_matrix(.4), qml.RX.compute_matrix(.2))
        target = np.exp(1j * angle) * target
    elif name == 'issue5308':
        target = np.eye(4, dtype=complex)
        target[1, 1] = target[2, 2] = np.cos(angle / 2)
        target[1, 2] = -1j * np.sin(angle / 2) * np.exp(.2j)
        target[2, 1] = -target[1, 2].conjugate()
    else:
        raise ValueError(name)
    ops = qml.QubitUnitary(target, wires=[0, 1]).decomposition()
    return target, operations(ops, 2)


def encode(matrix):
    return [matrix.real.tolist(), matrix.imag.tolist()]


if __name__ == '__main__':
    assert qml.__version__ == version
    records = []
    for name, value in json.load(sys.stdin):
        target, actual = example(name, value)
        assert np.allclose(actual.conj().T @ actual, np.eye(len(actual)), atol=1e-8, rtol=0)
        records.append(dict(program=name, value=value, version=version,
                            target=encode(target), actual=encode(actual)))
    print(json.dumps(records))
