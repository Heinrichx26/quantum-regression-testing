"""Use the same input and pass in old and fixed Qiskit installations."""
from versions import np, version, qiskit, QuantumCircuit, matrix, Operator, sys, json
from qiskit.transpiler import passes


def exercise(name,x):
    if name=='empty_gate':
        from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
        inner=QuantumCircuit(1,global_phase=x)
        qc=QuantumCircuit(1)
        qc.append(inner.to_gate(),[0])
        unroll=passes.UnrollCustomDefinitions(SessionEquivalenceLibrary,['x','rz','sx','cx'])
        return inner,unroll(qc)
    if name=='copy':
        from qiskit.circuit.library import QFT
        qc=QFT(1)
        _=qc.data
        qc.global_phase=x
        reference=QuantumCircuit(1,global_phase=x)
        reference.h(0)
        return reference,qc.copy()
    if name=='x_rotation':
        qc=QuantumCircuit(1)
        qc.x(0)
        qc.rx(x,0)
        return qc,passes.CommutativeCancellation()(qc)
    if name=='unroll':
        qc=QuantumCircuit(1)
        with qc.for_loop(range(3)):
            qc.global_phase=x
            qc.x(0)
        reference=QuantumCircuit(1,global_phase=3*x)
        reference.x(0)
        return reference,passes.UnrollForLoops()(qc)
    if name=='template':
        tmp=QuantumCircuit(2)
        tmp.cx(0,1)
        tmp.cx(0,1)
        qc=tmp.copy()
        qc.global_phase=x
        reference=QuantumCircuit(2,global_phase=x)
        return reference,passes.TemplateOptimization([tmp])(qc)
    raise ValueError(name)


if __name__=='__main__':
    assert version=='current' or version==qiskit.__version__
    records=[]
    for name,x in json.load(sys.stdin):
        reference,actual=exercise(name,x)
        records.append(dict(fix=name,value=x,version=qiskit.__version__,expected=matrix(reference),
                       actual=matrix(actual),error=float(abs(Operator(reference).data-Operator(actual).data).max())))
    print(json.dumps(records))
