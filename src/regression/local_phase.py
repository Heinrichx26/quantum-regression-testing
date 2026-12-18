"""Find small phase edits even when the compiled gate sequences differ."""
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import numpy as np
from detect_edit import identical, Intervention, ANGLE


def subprogram(qc, front, end, wires):
    body = QuantumCircuit(len(wires))
    for op in qc.data[front:end]:
        body.append(op.operation, [wires.index(w) for w in op.qubits])
    return Operator(body).data


def local_phase(left, right, max_width=3):
    if (left.qubits!=right.qubits or left.clbits!=right.clbits or left.num_parameters
            or right.num_parameters):
        return None
    n = min(len(left),len(right))
    front = next((i for i in range(n) if not identical(left.data[i],right.data[i])),n)
    tail = 0
    while tail<n-front and identical(left.data[-tail-1],right.data[-tail-1]):
        tail += 1
    end = len(left)-tail
    block = list(left.data[front:end])+list(right.data[front:len(right)-tail])
    if any(op.clbits or op.operation.name in ('measure','reset','barrier') for op in block):
        return None
    wires = list(dict.fromkeys(q for op in block for q in op.qubits))
    if not 1<=len(wires)<=max_width:
        return None
    a = subprogram(left,front,end,wires)
    b = subprogram(right,front,len(right)-tail,wires)
    change = b@a.conj().T
    diagonal = np.diag(change)/change[0,0] if abs(change[0,0])>.99 else None
    if diagonal is None:
        return None
    selected = np.flatnonzero(abs(diagonal-1)>1e-10)
    if not selected.size:
        return None
    # Positive controls imply that precisely the supersets of one bitmask acquire a phase.
    mask = int(selected[0])
    affected = (np.arange(len(a)) & mask)==mask
    angle = float(np.angle(diagonal[mask]))
    if not np.allclose(np.diag(np.exp(1j*angle*affected))@a*change[0,0],b,rtol=0,atol=1e-10):
        return None
    target = [w for i,w in enumerate(wires) if mask>>i & 1]
    template = left.copy_empty_like()
    for op in left.data[:end]:
        template.append(op.operation,op.qubits,op.clbits)
    if len(target)==1:
        template.p(ANGLE,target[0])
    else:
        template.mcp(ANGLE,target[:-1],target[-1])
    for op in left.data[end:]:
        template.append(op.operation,op.qubits,op.clbits)
    return Intervention(template,0.,angle,1)
