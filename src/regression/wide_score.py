"""Adaptive tensor rank and grouped contractions for sparse measured histograms."""
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.circuit.library import PhaseGate, U1Gate, CPhaseGate, CU1Gate
from tangent_score import predict


def adapt(path, base):
    state, output = base
    chosen = 8
    if state.loss < .005:
        return base, chosen
    for rank in (24, 64, 48):
        try:
            candidate, mapping = predict(path, rank)
        except np.linalg.LinAlgError:
            continue
        if candidate.loss < state.loss:
            chosen, state, output = rank, candidate, mapping
        if state.loss < .005 or rank == 64:
            break
    return (state,output), chosen


def lookup(direction, keys):
    """Reuse identical prefixes and suffixes of the queried words."""
    state, mapping = direction
    words = np.array(keys,dtype=np.uint64)
    split = len(state.sites)//2
    def contract(indices):
        prefix = np.zeros(len(words),np.uint64)
        prev = np.zeros(1,np.uint64)
        table = np.ones((1,1),complex)
        for i in indices:
            bit = (words >> mapping[state.order[i]]) & 1
            prefix = (prefix<<1)|bit
            distinct, inverse = np.unique(prefix,return_inverse=True)
            parent = np.searchsorted(prev,distinct>>1)
            pairs = []
            site = state.sites[i]
            if i>=split:
                site = site.swapaxes(-1,-3)
            for value in range(2):
                indices_for_bit = np.flatnonzero((distinct&1)==value)
                block = site[...,value,:]
                if i == state.center:
                    block = block[:,None,:,:]
                    product = (table[parent[indices_for_bit],None,:] @ block).squeeze(-2)
                else:
                    product = table[...,parent[indices_for_bit],:] @ block
                pairs.append((indices_for_bit,product))
            shape = pairs[0][1].shape
            table = np.empty((*shape[:-2],len(distinct),shape[-1]), complex)
            for rows,product in pairs:
                table[...,rows,:] = product
            prev=distinct
        return table[...,inverse,:]
    left = contract(range(split))
    right = contract(range(len(state.sites)-1,split-1,-1))
    amplitude,tangent = np.sum(left*right,axis=-1)
    return 2*np.real(amplitude.conj()*tangent)


def dense_midpoint(path):
    """Memory-capped forward differentiation when a rank cap discards the signal."""
    width = path.template.num_qubits
    if width > 16:
        raise ValueError('Dense tangent exceeds the configured width')
    delta = path.stop-path.start
    direction = delta/max(1e-15,np.linalg.norm(delta))
    args = dict(zip(path.template.parameters,zip((path.start+path.stop)/2,direction),strict=True))
    shape = (2,)*width
    state = np.zeros((2,*shape),complex)
    state.flat[0] = 1.
    output = {}
    for item in path.template:
        gate = item.operation
        if gate.name == 'barrier':
            continue
        axes = [width-1-path.template.find_bit(q).index for q in reversed(item.qubits)]
        if gate.name == 'measure':
            output[path.template.find_bit(item.clbits[0]).index] = axes[0]
            continue
        targets = list(range(len(axes)))
        def apply(matrix, vector):
            moved = np.moveaxis(vector,axes,targets)
            product = matrix @ moved.reshape(len(matrix),-1)
            return np.moveaxis(product.reshape(shape),targets,axes)
        previous = state[0]
        if gate.is_parameterized():
            center,speed = args[gate.params[0]]
            def matrix(x):
                bound = gate.to_mutable()
                bound.params = [x,*gate.params[1:]]
                return Operator(bound).data
            scale = 2 if isinstance(gate,(PhaseGate,U1Gate,CPhaseGate,CU1Gate)) else 2*np.sqrt(2)
            derivative = (matrix(center+np.pi/2)-matrix(center-np.pi/2))*speed/scale
            value = matrix(center)
            tangent = apply(value,state[1])+apply(derivative,previous)
        else:
            value = Operator(gate).data
            tangent = apply(value,state[1])
        state = np.stack([apply(value,previous),tangent])
    result = 2*np.real(state[0].conj()*state[1])
    return result.transpose([output[i] for i in reversed(range(width))]).ravel()
