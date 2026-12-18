"""Certify reflection symmetry of an observed single-phase program before sampling."""
from dataclasses import dataclass
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.circuit.library import PhaseGate, RZGate, U1Gate, MCPhaseGate, CPhaseGate
from specialize import DIAGONAL
from simulate import split


@dataclass(frozen=True)
class Reflection:
    axis: float
    left: float
    right: float
    scale: float
    residual: float


def reduce_controls(circuit):
    """A positive controlled phase is symmetric in its target and controls."""
    fixed = dict.fromkeys(circuit.qubits, 0)
    for i, item in enumerate(circuit):
        gate = item.operation
        if isinstance(gate, (MCPhaseGate, CPhaseGate)) and gate.ctrl_state == 2**gate.num_ctrl_qubits-1:
            free = [q for q in item.qubits if fixed.get(q) != 1]
            if len(free) == 1 and getattr(gate.params[0], 'parameters', ()):
                result = circuit.copy()
                result.data[i] = item.replace(operation=PhaseGate(gate.params[0]), qubits=tuple(free))
                return result
        if gate.name in DIAGONAL or gate.name == 'barrier':
            continue
        for q in item.qubits:
            if gate.name in ('x', 'y') and q in fixed:
                fixed[q] ^= 1
            else:
                fixed.pop(q, None)
    return circuit


def reflection_axis(circuit):
    """Require a common quadrature for all basis inputs of the mixing wires."""
    if circuit.num_parameters != 1:
        return None
    body, _ = split(circuit)
    parameter, = body.parameters
    sites = [item.operation for item in body if any(parameter in getattr(p, 'parameters', ())
                                                  for p in item.operation.params)]
    if (len(sites) != 1 or not isinstance(sites[0], (PhaseGate, RZGate, U1Gate))
            or sites[0].params[0] != parameter):
        return None
    # Real gates (up to a global phase) commute with complex conjugation.
    # A gate-wise certificate works on arbitrarily many wires.
    if any(item.operation.name == 'reset' or len(item.qubits) > 3 for item in body):
        return None
    real = True
    for item in body:
        if item.operation.is_parameterized() or item.operation.name == 'barrier':
            continue
        gate = Operator(item.operation).data
        pivot = gate.flat[abs(gate).argmax()]
        if abs((gate * pivot.conjugate()).imag).max() > 1e-13:
            real = False
            break
    if real:
        return 0., 0.
    if body.num_qubits > 3:
        return None
    # Up to a common phase, U(t) = A + exp(i*t) B. Recover the two
    # coefficients at fixed quadrature points, independent of the patch angles.
    zero = Operator(body.assign_parameters([0.])).data
    pi = Operator(body.assign_parameters([np.pi])).data
    if isinstance(sites[0], RZGate):
        pi *= 1j
    cross = (zero+pi).conj() * (zero-pi) / 4
    # Vary the inputs of all wires starting with a mixing gate. The others
    # have the declared zero input, including ancillas initialized by X.
    first = {}
    for item in body:
        if item.operation.name != 'barrier':
            for q in item.qubits:
                first.setdefault(body.find_bit(q).index, item.operation.name)
    mixing = sum(1 << i for i, name in first.items() if name in ('h','sx','sxdg','ry','rx'))
    if mixing:
        columns = np.arange(cross.shape[1])
        cross = cross[:, (columns & mixing) == columns]
    largest = cross.flat[abs(cross).argmax()]
    if abs(largest) < 1e-12:
        return None
    axis = -float(np.angle(largest))
    # Bound the total variation from dropping the odd component at both endpoints.
    error = 2*abs((cross*np.exp(1j*axis)).imag).sum(axis=0).max()
    if error < 1e-11:
        return axis, float(error)
    return None


def reflect(circuit, start, stop):
    """Select opposite extrema only when they give a strictly smaller scale."""
    symmetry = reflection_axis(circuit)
    if symmetry is None:
        return None
    axis, error = symmetry
    gap = np.sin((stop-start)/2)
    coefficient = -np.sin((start+stop)/2-axis)*gap
    scale = abs(coefficient)
    if not 1e-11 < scale < abs(gap)-1e-12:
        return None
    low, high = axis+np.pi, axis
    if coefficient < 0:
        low, high = high, low
    return Reflection(axis, low, high, float(scale), error)
