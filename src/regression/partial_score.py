"""Small-register forward differentiation for controlled and partially measured programs."""
from dataclasses import dataclass
import numpy as np
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import PhaseGate, U1Gate, CPhaseGate, CU1Gate


@dataclass
class Marginal:
    values: np.ndarray

    def score(self,keys,output):
        return self.values[keys]


def marginal(path):
    circuit=path.template
    width=circuit.num_qubits
    if width>7:
        return None
    delta=path.stop-path.start
    speed=delta/max(1e-15,np.linalg.norm(delta))
    points=dict(zip(circuit.parameters,zip((path.start+path.stop)/2,speed),strict=True))
    state=Statevector.from_int(0,2**width)
    tangent=Statevector(np.zeros(2**width,complex))
    wires={}
    for item in circuit:
        gate=item.operation
        bits=[circuit.find_bit(q).index for q in item.qubits]
        if gate.name=='barrier':
            continue
        if gate.name=='measure':
            wires[circuit.find_bit(item.clbits[0]).index]=bits[0]
            continue
        if wires or gate.name=='reset':
            return None
        if gate.params and getattr(gate.params[0],'parameters',()):
            if gate.params[0] not in points:
                return None
            center,rate=points[gate.params[0]]
            def bound(theta):
                result=gate.to_mutable()
                result.params=[theta,*gate.params[1:]]
                return result
            plus=state.evolve(bound(center+np.pi/2),bits)
            minus=state.evolve(bound(center-np.pi/2),bits)
            divisor=2. if isinstance(gate,(PhaseGate,U1Gate,CPhaseGate,CU1Gate)) else 2*np.sqrt(2)
            gate=bound(center)
            tangent=tangent.evolve(gate,bits)+(plus-minus)*(rate/divisor)
        else:
            tangent=tangent.evolve(gate,bits)
        state=state.evolve(gate,bits)
    if len(wires)!=circuit.num_clbits or len(set(wires.values()))!=len(wires):
        return None
    gradient=2*np.real(state.data.conj()*tangent.data)
    basis=np.arange(2**width)
    codes=sum(((basis>>q)&1)<<bit for bit,q in wires.items())
    values=np.bincount(codes,weights=gradient,minlength=2**len(wires))
    return Marginal(values),wires
