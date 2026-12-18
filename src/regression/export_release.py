"""Run one SDK in a fresh interpreter. Emit bound operations, wires and phases."""
from versions import build, version, qiskit, QuantumCircuit, matrix, np, sys, json


def extra(family, value):
    from qiskit import converters, transpiler
    qc = QuantumCircuit(2, global_phase=value)
    qc.h(0)
    qc.cx(0, 1)
    if family=='dag_roundtrip':
        return converters.dagdependency_to_circuit(converters.circuit_to_dagdependency(qc))
    if family=='layers':
        result = QuantumCircuit(2, global_phase=value)
        dag = converters.circuit_to_dag(qc)
        for layer in dag.serial_layers():
            result.compose(converters.dag_to_circuit(layer['graph']), inplace=True)
        return result
    if family=='router':
        from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import (
            Commuting2qGateRouter, SwapStrategy)
        return Commuting2qGateRouter(SwapStrategy.from_line([0, 1]))(qc)
    if family=='phase_run':
        qc = QuantumCircuit(1)
        qc.p(np.pi, 0)
        qc.p(np.pi, 0)
        return transpiler.passes.CommutativeCancellation()(qc)
    return build(family,value)


def export(family, value):
    body = extra(family, value)
    operations = []
    for item in body.data:
        gate = item.operation
        wires = [body.find_bit(bit).index for bit in item.qubits]
        params = matrix(gate) if gate.name=='unitary' else list(map(float,gate.params))
        operations.append([gate.name, wires, params])
    return dict(sdk=qiskit.__version__, family=family, value=value, qubits=body.num_qubits,
                phase=float(body.global_phase), operations=operations, operator=matrix(body))


if __name__=='__main__':
    assert version=='current' or version==qiskit.__version__
    print(json.dumps([export(name,x) for name,x in json.load(sys.stdin)]))
