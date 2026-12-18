"""Reduce the angular length of a patch by exact one-wire block synthesis."""
import numpy as np
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator
from multi_edit import PathProbe, plan
from detect_edit import identical


def product(items):
    result = np.eye(2, dtype=complex)
    for item in items:
        result = Operator(item.operation).data @ result
    return result


def axis(a, b, initial, terminal):
    # Input column phases and terminal row phases can be chosen freely.
    if initial and terminal:
        a, b = abs(a), abs(b)
        a[0, 1] *= -1
        b[0, 1] *= -1
    if initial:
        b = b @ np.diag(np.exp(-1j * np.angle(np.diag(a.conj().T @ b))))
    elif terminal:
        b = np.diag(np.exp(-1j * np.angle(np.diag(b @ a.conj().T)))) @ b
    relative = b @ a.conj().T
    relative /= np.sqrt(np.linalg.det(relative))
    if np.trace(relative).real < 0:
        relative *= -1
    sine, basis = np.linalg.eigh((relative - relative.conj().T)/(2j))
    length = np.arctan2(sine[-1], np.trace(relative).real / 2)
    return basis.conj().T @ a, float(2*length), basis


def windows(circuit):
    # Collect adjacent one-wire operations even if other wires are interleaved.
    prior = set()
    pending = {}
    for i, item in enumerate(circuit):
        if item.operation.name == 'barrier':
            continue
        if len(item.qubits) == 1 and item.operation.name != 'measure':
            pending.setdefault(item.qubits[0], []).append(i)
            continue
        for q in item.qubits:
            if q in pending:
                yield pending.pop(q), q not in prior, item.operation.name == 'measure'
            prior.add(q)
        yield [i], False, False
    for q, indices in pending.items():
        yield indices, q not in prior, False


def compress(left, right, original=None):
    if original is None:
        original = plan(left, right)
    if original is None:
        return None
    compiled = left.copy_empty_like()
    slots = ParameterVector('arc', len(original.start))
    start, stop = [], []
    for indices, initial, terminal in windows(left):
        old = [left.data[i] for i in indices]
        new = [right.data[i] for i in indices]
        changed = [j for j, (a,b) in enumerate(zip(old,new)) if not identical(a,b)]
        if not changed:
            for item in old:
                compiled.append(item.operation, item.qubits, item.clbits)
            continue
        slot = slots[len(start)]
        if len(old[0].qubits) == 1:
            first, span, last = axis(product(old), product(new), initial, terminal)
            cost = sum(abs(np.sin((new[j].operation.params[0]-old[j].operation.params[0])/2))
                       for j in changed)
            if span < 1e-12:
                for item in old:
                    compiled.append(item.operation, item.qubits, item.clbits)
                continue
            if np.sin(span/2) < cost - 1e-11:
                qubit = old[0].qubits[0]
                compiled.unitary(first, [qubit])
                compiled.rz(slot, qubit)
                compiled.unitary(last, [qubit])
                start.append(0.)
                stop.append(span)
                continue
        for j, item in enumerate(old):
            gate = item.operation
            if j in changed:
                gate = gate.to_mutable()
                gate.params = [slots[len(start)], *gate.params[1:]]
                start.append(item.operation.params[0])
                stop.append(new[j].operation.params[0])
            compiled.append(gate, item.qubits, item.clbits)
    updated = PathProbe(compiled, np.asarray(start, float), np.asarray(stop, float))
    if len(start) == len(original.start) and np.isclose(
            abs(np.sin((updated.stop-updated.start)/2)).sum(),
            abs(np.sin((original.stop-original.start)/2)).sum(), atol=1e-12, rtol=0):
        return original
    return updated
