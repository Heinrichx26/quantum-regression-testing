"""Bugs4Q ports to current Qiskit. Read the changed operations from the archive."""
from math import pi
from ast import literal_eval
import re
from qiskit import QuantumCircuit


def grover(source):
    # Search, phase flag, and three scratch qubits in the original order.
    fixed = 'Return ancillaries' in source
    q = QuantumCircuit(8, 4)
    q.x(4)
    q.h(4)
    q.h(range(4))
    for _ in range(2):
        q.x(2)
        q.ccx(1, 2, 5)
        q.ccx(3, 5, 6)
        if not fixed:
            q.x(2)
        q.ccx(0, 1, 7)
        q.x([5, 6, 7])
        q.ccx(6, 7, 4)
        if fixed:
            q.x(4)
        q.x([5, 6, 7])
        if fixed:
            q.ccx(0, 1, 7)
            q.ccx(3, 5, 6)
            q.ccx(1, 2, 5)
            q.x(2)
        else:
            q.x(4)
            q.reset([5, 6, 7])
        q.h(range(4))
        q.x(range(4))
        q.ccx(0, 1, 5)
        q.ccx(2, 5, 6)
        q.ccx(3, 6, 4)
        q.x(range(4))
        q.x(4)
        if fixed:
            q.ccx(2, 5, 6)
            q.ccx(0, 1, 5)
        q.h(range(4))
        q.reset([5, 6, 7])
    q.measure(range(4), range(4))
    return q


def port(name, source):
    if name == 'grover':
        return grover(source)
    if name in ('se9', 'aer7'):
        q = QuantumCircuit(3, 3)
        q.x(0)
        if name == 'se9':
            q.cx(0, 1)
        line = next(line for line in source.splitlines() if '.measure(' in line)
        q.measure(*literal_eval(line[line.index('('):]))
        return q
    if name == 'bell':
        q = QuantumCircuit(2, 2)
        q.x(0 if "from_label('01')" in source else 1)
        q.h(0)
        q.cx(0, 1)
        # Z measurement of the two states originally displayed on the Q-sphere.
    if name == 'toffoli':
        q = QuantumCircuit(3, 3)
        q.reset(range(3))
        q.x([0, 1])
        q.ccx(*literal_eval(re.search(r'ccx([(][0-9,]+[)])', source)[1]))
    if name == 'hadamard':
        q = QuantumCircuit(2, 2)
        q.h(0)
        if '.h(1)' in source:
            q.h(1)
        else:
            q.x(1)
        q.cx(0, 1)
    if name == 'fourier':
        q = QuantumCircuit(3, 3)
        q.h(range(3))
        q.z(2)
        q.s(1)
        q.z(0)
        q.t(0)
        transform = QuantumCircuit(3)
        transform.swap(0, 2)
        for i in range(3):
            transform.h(i)
            for j in range(i+1, 3):
                transform.cp(-pi/2**(j-i), j, i)
        q.compose(transform.inverse() if 'circuit.inverse()' in source else transform, inplace=True)
    if name == 'se15':
        q = QuantumCircuit(4, 3)
        q.x(3)
        q.h(range(3))
        for i in range(3):
            q.cp(2*pi*.78*2**(2-i), i, 3)
        if 'circ.swap' in source:
            q.swap(0, 2)
            for i in reversed(range(3)):
                q.h(i)
                for j in reversed(range(i)):
                    q.cp(-2*pi/2**(i-j+1), i, j)
        else:
            for i in reversed(range(3)):
                for m in range(3-i, 1, -1):
                    q.cp(-2*pi/2**m, i+m-1, i)
                q.h(i)
    q.measure(range(q.num_clbits), range(q.num_clbits))
    return q
