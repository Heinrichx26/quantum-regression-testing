"""Endpoint-preserving probes for simultaneous changes to several rotation angles."""
from dataclasses import dataclass
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from angle_cases import FIRST
from detect_edit import identical


@dataclass
class PathProbe:
    template: QuantumCircuit
    start: np.ndarray
    stop: np.ndarray

    def settings(self):
        # Consecutive hybrids differ at just one site. The sum telescopes, so
        # opposing changes cancel before testing, even with a nonlinear circuit.
        gap = np.sin((self.stop - self.start) / 2)
        scale = float(abs(gap).sum())
        if not 0 < scale < 1:
            return 1., np.ones(1), np.array([[self.start, self.stop]])
        angles = np.repeat(self.start[None, :], len(gap), axis=0)
        rows, cols = np.tril_indices(len(gap), -1)
        angles[rows, cols] = self.stop[cols]
        pairs = np.repeat(angles[:, None], 2, axis=1)
        midpoint = (self.start + self.stop) / 2
        half = np.copysign(np.pi / 2, gap)
        indices = np.arange(len(gap))
        pairs[indices, 0, indices] = midpoint - half
        pairs[indices, 1, indices] = midpoint + half
        return scale, abs(gap) / scale, pairs


def plan(left, right):
    if (left.num_parameters or right.num_parameters or len(left) != len(right)
            or left.qubits != right.qubits or left.clbits != right.clbits):
        return None
    edits = []
    measured = False
    for i, (x, y) in enumerate(zip(left, right)):
        if x.operation.name == 'measure':
            measured = True
        elif measured or x.operation.name == 'reset':
            return None
        if identical(x, y):
            continue
        a, b = x.operation, y.operation
        if (not isinstance(a, FIRST) or type(a) is not type(b) or x.qubits != y.qubits
                or x.clbits != y.clbits or a.params[1:] != b.params[1:]
                or getattr(a, 'ctrl_state', None) != getattr(b, 'ctrl_state', None)):
            return None
        edits.append((i, float(a.params[0]), float(b.params[0])))
    if not edits:
        return None
    template = left.copy()
    params = ParameterVector('path', len(edits))
    for param, (i, _, _) in zip(params, edits):
        item = template.data[i]
        gate = item.operation.to_mutable()
        gate.params = [param, *gate.params[1:]]
        template.data[i] = item.replace(operation=gate)
    _, start, stop = np.array(edits).T
    return PathProbe(template, start, stop)
