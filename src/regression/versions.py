"""Extract actual release outputs in a separate interpreter per historical SDK."""
import json
import sys
from pathlib import Path

version=sys.argv[1]
if version!='current':
    sys.path.insert(0,str(Path(__file__).parent/'vendor'/('v'+version.replace('.','_'))))
import qiskit
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp
from qiskit.circuit.library import RZGate, PauliEvolutionGate
from qiskit.transpiler.passes import InverseCancellation, CommutativeCancellation


def matrix(qc):
    u=Operator(qc).data
    return [u.real.tolist(),u.imag.tolist()]


def atomic(circuit,operator,time):
    circuit.rx(2*operator.coeffs[0].real*time,0)


def build(family,value):
    if family=='mcrz':
        qc=QuantumCircuit(3)
        qc.mcrz(value,[0,1],2)
    elif family=='inverse':
        qc=QuantumCircuit(1)
        for a in (0.,value,0.):
            qc.rz(a,0)
        qc=InverseCancellation([RZGate(0)])(qc)
    elif family=='identity':
        qc=PauliEvolutionGate(SparsePauliOp(['I'],[1.]),time=value).definition
    elif family=='sxdg':
        qc=QuantumCircuit(2)
        qc.sxdg(1)
        qc.sx(0)
        qc.sxdg(1)
        qc=CommutativeCancellation()(qc)
    elif family in ('LieTrotter','SuzukiTrotter','QDrift'):
        from qiskit import synthesis
        op=SparsePauliOp(['X'],[value])
        cls=getattr(synthesis,family)
        params={'atomic_evolution':atomic} if version=='2.6.2' else {}
        qc=cls(**params).synthesize(PauliEvolutionGate(op,time=1.))
    else:
        raise ValueError(family)
    return qc


def run(family,value):
    qc=build(family,value)
    return dict(actual=qiskit.__version__,family=family,value=value,operator=matrix(qc),
                gates=[(op.operation.name,str(op.operation.params)) for op in qc.data])


if __name__=='__main__':
    assert version=='current' or version==qiskit.__version__
    print(json.dumps([run(family,x) for family,x in json.loads(sys.stdin.read())]))
