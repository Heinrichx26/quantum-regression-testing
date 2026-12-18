"""A bounded-bond, first-order forward pass at the patch midpoint.

The moving center stores two channels: the state and its directional derivative.
They share all other tensors. The only input to scoring is a set of observed keys.
"""
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.circuit.library import PhaseGate, U1Gate, CPhaseGate, CU1Gate


class TangentState:
    def __init__(self, width, rank):
        self.rank = rank
        zero = np.array([1., 0.], dtype=complex).reshape(1, 2, 1)
        self.sites = [zero] * width
        self.sites[0] = np.stack((zero, np.zeros_like(zero)))
        self.center = 0
        self.order = list(range(width))
        self.loss = 0.

    def split(self, block, toward_right):
        _, left, _, _, right = block.shape
        if toward_right:
            matrix = block.transpose(1, 2, 0, 3, 4).reshape(left*2, 4*right)
        else:
            matrix = block.reshape(4*left, 2*right)
        u, singular, v = np.linalg.svd(matrix, full_matrices=False)
        size = min(self.rank, max(1, int((singular > 1e-13).sum())))
        self.loss += float(np.sum(singular[size:]**2))
        u, v = u[:, :size], v[:size]
        if toward_right:
            center = (singular[:size, None]*v).reshape(size, 2, 2, right)
            return u.reshape(left, 2, size), center.transpose(1, 0, 2, 3)
        center = (u*singular[:size]).reshape(2, left, 2, size)
        return center, v.reshape(size, 2, right)

    def move(self, index):
        while self.center != index:
            go_right = self.center < index
            j = self.center if go_right else self.center-1
            x, y = self.sites[j:j+2]
            if go_right:
                block = np.einsum('alij,jkr->alikr', x, y)
            else:
                block = np.einsum('lij,ajkr->alikr', x, y)
            self.sites[j:j+2] = self.split(block, go_right)
            self.center += 1 if go_right else -1

    def apply(self, wires, gate, derivative):
        positions = [self.order.index(w) for w in wires]
        j = min(positions)
        self.move(j)
        if len(wires) == 1:
            site = self.sites[j]
            value = np.einsum('oi,alir->alor', gate, site)
            if derivative is not None:
                value[1] += np.einsum('oi,lir->lor', derivative, site[0])
            self.sites[j] = value
            return
        # Bring distant sites together by changing the tensor order only.
        for i in range(j, max(positions)-1):
            x, y = self.sites[i:i+2]
            block = np.einsum('alij,jkr->alkir', x, y)
            self.sites[i:i+2] = self.split(block, True)
            self.order[i:i+2] = self.order[i:i+2][::-1]
            self.center += 1
        j = self.center
        x, y = self.sites[j:j+2]
        block = np.einsum('alij,jkr->alikr', x, y)
        # Qiskit puts the first operand in the least significant bit.
        perm = [0, 2, 1, 3] if positions[0] < positions[1] else [0, 1, 2, 3]
        indices = np.ix_(perm, perm)
        value = np.einsum('uvij,alijr->aluvr', gate[indices].reshape(2,2,2,2), block)
        if derivative is not None:
            value[1] += np.einsum('uvij,lijr->luvr', derivative[indices].reshape(2,2,2,2), block[0])
        self.sites[j:j+2] = self.split(value, True)
        self.center += 1

    def score(self, keys, output):
        words = np.asarray(keys, dtype=np.uint64)
        chain = np.ones((len(words), 1), dtype=complex)
        for i, site in enumerate(self.sites):
            bit = (words >> output[self.order[i]]) & 1
            if i < self.center:
                chain = np.einsum('nl,lnr->nr', chain, site[:, bit, :])
            elif i == self.center:
                chain = np.einsum('nl,alnr->anr', chain, site[:, :, bit, :])
            else:
                chain = np.einsum('anl,lnr->anr', chain, site[:, bit, :])
        amplitude, tangent = chain[:, :, 0]
        return 2 * np.real(amplitude.conj() * tangent)


def predict(path, rank=8):
    """Return an output-key scoring function. No endpoint simulation is required."""
    circuit = path.template
    delta = path.stop - path.start
    direction = delta / max(np.linalg.norm(delta), 1e-15)
    values = dict(zip(circuit.parameters, zip((path.start + path.stop)/2, direction), strict=True))
    state = TangentState(circuit.num_qubits, rank)
    output = {}
    for item in circuit:
        wires = [circuit.find_bit(q).index for q in item.qubits]
        op = item.operation
        if op.name == 'barrier':
            continue
        if op.name == 'measure':
            output[wires[0]] = circuit.find_bit(item.clbits[0]).index
            continue
        if output or len(wires) not in (1,2) or op.name == 'reset':
            return None
        derivative = None
        if op.is_parameterized():
            if op.params[0] not in values:
                return None
            mid, speed = values[op.params[0]]
            gate = op.to_mutable()
            def matrix(theta):
                gate.params = [theta, *op.params[1:]]
                return Operator(gate).data
            scale = 2 if isinstance(op, (PhaseGate, U1Gate, CPhaseGate, CU1Gate)) else 2*np.sqrt(2)
            derivative = speed * (matrix(mid+np.pi/2)-matrix(mid-np.pi/2)) / scale
            value = matrix(mid)
        else:
            value = Operator(op).data
        state.apply(wires, value, derivative)
    if sorted(output.values()) != list(range(circuit.num_qubits)):
        return None
    return state, output
