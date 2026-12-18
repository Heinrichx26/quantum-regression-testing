"""Compile two-eigenphase edits, including open controls and spectator qubits."""
import numpy as np
from qiskit.exceptions import QiskitError
from detect_edit import identical, Intervention, ANGLE
from specialize import DIAGONAL
from local_phase import subprogram


def phase_cube(change):
    """Recognize an eigenprojector that fixes some subset of computational bits."""
    if not np.allclose(change, np.diag(np.diag(change)), rtol=0, atol=1e-11):
        return None
    diagonal = np.diag(change) / change[0, 0]
    marked = abs(diagonal - 1) > 1e-10
    if not marked.any():
        return None
    phase = np.angle(diagonal[marked][0])
    if not np.allclose(diagonal, np.exp(1j * phase * marked), rtol=0, atol=1e-10):
        return None
    indices = np.arange(len(change))
    for support, angle in [(marked, phase), (~marked, -phase)]:
        basis = indices[support]
        ones = int(np.bitwise_and.reduce(basis))
        varies = int(np.bitwise_or.reduce(basis)) ^ ones
        mask = (len(change) - 1) ^ varies
        if np.array_equal((indices & mask) == ones, support):
            return mask, ones, float(angle)
    return None


def restrict_diagonal(prefix, wires, matrix):
    """Restrict a common diagonal block to bits fixed by the input prefix."""
    if not np.allclose(matrix, np.diag(np.diag(matrix)), atol=1e-11, rtol=0):
        return None
    fixed = dict.fromkeys(wires, 0)
    for item in prefix:
        if item.operation.name in DIAGONAL or item.operation.name == 'barrier':
            continue
        for q in item.qubits:
            if q in fixed:
                if item.operation.name in ('x', 'y'):
                    fixed[q] ^= 1
                else:
                    del fixed[q]
    if not fixed:
        return None
    free = [q for q in wires if q not in fixed]
    slots = np.arange(len(matrix))
    for q, bit in fixed.items():
        slots = slots[(slots >> wires.index(q)) & 1 == bit]
    return free, matrix[np.ix_(slots, slots)]


def controlled_phase(left, right, width=3):
    if (left.num_parameters or right.num_parameters or left.qubits != right.qubits
            or left.clbits != right.clbits):
        return None
    n = min(len(left), len(right))
    first = next((i for i in range(n) if not identical(left.data[i], right.data[i])), n)
    tail = 0
    while tail < n - first and identical(left.data[-1-tail], right.data[-1-tail]):
        tail += 1
    end = len(left) - tail
    region = list(left.data[first:end]) + list(right.data[first:len(right)-tail])
    if any(x.clbits or x.operation.name in ('reset', 'measure', 'barrier') for x in region):
        return None
    wires = list(dict.fromkeys(q for x in region for q in x.qubits))
    if not 1 <= len(wires) <= width:
        return None
    try:
        a = subprogram(left, first, end, wires)
        b = subprogram(right, first, len(right)-tail, wires)
    except QiskitError:
        return None
    cube = phase_cube(b @ a.conj().T)
    if cube is None:
        return None
    mask, ones, angle = cube
    selected = [q for i, q in enumerate(wires) if (mask >> i) & 1]
    invert = [q for i, q in enumerate(wires) if ((mask ^ ones) >> i) & 1]
    circuit = left.copy_empty_like()
    reduced = restrict_diagonal(left.data[:first], wires, a)
    for item in left.data[:end if reduced is None else first]:
        circuit.append(item.operation, item.qubits, item.clbits)
    if reduced is not None:
        free, block = reduced
        if free:
            circuit.unitary(block, free)
    for q in invert:
        circuit.x(q)
    if len(selected) == 1:
        circuit.p(ANGLE, selected[0])
    else:
        circuit.mcp(ANGLE, selected[:-1], selected[-1])
    for q in invert:
        circuit.x(q)
    for item in left.data[end:]:
        circuit.append(item.operation, item.qubits, item.clbits)
    return Intervention(circuit, 0., angle, 1)
