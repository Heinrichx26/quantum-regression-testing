"""Specialize on basis inputs, then retain only gates reaching an observed output."""
from qiskit import QuantumCircuit
from qiskit.circuit import ControlledGate

DIAGONAL = {'p', 's', 'sdg', 't', 'tdg', 'rz', 'z', 'id', 'u1', 'rzz', 'cp', 'cz', 'cu1'}


def specialize(circuit):
    known = [0] * circuit.num_qubits
    gates, outputs = [], []

    def materialize(wire):
        if known[wire] == 1:
            gates.append(('x', [wire]))
        known[wire] = None

    def process(gate, wires):
        if isinstance(gate, ControlledGate):
            count = gate.num_ctrl_qubits
            controls = [known[w] for w in wires[:count]]
            if any(bit is not None and bit != (gate.ctrl_state >> i) & 1 for i, bit in enumerate(controls)):
                return
            if None not in controls and gate.base_gate is not None:
                process(gate.base_gate, wires[count:])
                return
        if all(known[w] is not None for w in wires):
            if gate.name in DIAGONAL:
                return
            if gate.name in ('x', 'y'):
                known[wires[0]] ^= 1
                return
            if gate.name == 'swap':
                i, j = wires
                known[i], known[j] = known[j], known[i]
                return
        for wire in wires:
            materialize(wire)
        gates.append((gate, wires))
        if gate.name == 'reset':
            known[wires[0]] = 0

    for op in circuit.data:
        wires = [circuit.find_bit(q).index for q in op.qubits]
        if op.operation.name == 'measure':
            outputs.append((wires[0], circuit.find_bit(op.clbits[0]).index))
        elif op.operation.name != 'barrier':
            process(op.operation, wires)
    for wire, _ in outputs:
        materialize(wire)
    needed = {w for w, _ in outputs}
    retained = []
    for gate, wires in reversed(gates):
        if not needed.isdisjoint(wires):
            retained.append((gate, wires))
            needed.update(wires)
    result = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for gate, wires in reversed(retained):
        if gate == 'x':
            result.x(wires[0])
        else:
            result.append(gate, wires)
    for wire, bit in outputs:
        result.measure(wire, bit)
    return result
