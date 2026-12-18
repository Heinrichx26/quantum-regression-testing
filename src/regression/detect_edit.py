"""Select a certified parameter intervention from two bound Qiskit programs."""
from dataclasses import dataclass
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UGate, U3Gate
from angle_cases import ANGLE, FIRST
from spectral import nodes


@dataclass
class Intervention:
    circuit: QuantumCircuit
    start: float
    stop: float
    occurrences: int

    def settings(self):
        return nodes(self.start,self.stop,self.occurrences)


def identical(a,b):
    if a.qubits != b.qubits or a.clbits != b.clbits or a.operation != b.operation:
        return False
    left, right = a.operation.params, b.operation.params
    return len(left) == len(right) and all(np.array_equal(x, y) for x, y in zip(left, right))


def at_zero(gate):
    return isinstance(gate,FIRST) and not isinstance(gate,(UGate,U3Gate))


def insertion(short,long):
    pos=next((i for i,a in enumerate(short) if not identical(a,long.data[i])),len(short))
    op=long.data[pos].operation
    if not at_zero(op):
        return None
    if any(not identical(short.data[i],long.data[i+1]) for i in range(pos,len(short))):
        return None
    return pos


def detect(left,right):
    if (left.qubits!=right.qubits or left.clbits!=right.clbits or left.num_parameters or right.num_parameters):
        return None
    if abs(len(left)-len(right))==1:
        short,long=sorted([left,right],key=len)
        pos=insertion(short,long)
        if pos is None:
            return None
        result=long.copy()
        theta=float(result.data[pos].operation.params[0])
        start,stop=(0.,theta) if short is left else (theta,0.)
        indices=[pos]
    elif len(left)==len(right):
        indices=[]
        for i,(a,b) in enumerate(zip(left,right)):
            if identical(a,b):
                continue
            x,y=a.operation,b.operation
            if (a.qubits!=b.qubits or a.clbits!=b.clbits or type(x)!=type(y) or not isinstance(x,FIRST)
                    or x.params[1:]!=y.params[1:] or x.params[0]==y.params[0]
                    or getattr(x,'ctrl_state',None)!=getattr(y,'ctrl_state',None)):
                return None
            pair=float(x.params[0]),float(y.params[0])
            if indices and pair!=(start,stop):
                return None
            start,stop=pair
            indices.append(i)
        if not indices:
            return None
        result=left.copy()
    else:
        return None
    for i in indices:
        item=result.data[i]
        gate=item.operation.to_mutable()
        gate.params=[ANGLE,*gate.params[1:]]
        result.data[i]=item.replace(operation=gate)
    return Intervention(result,start,stop,len(indices))
