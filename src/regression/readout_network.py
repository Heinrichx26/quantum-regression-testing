"""Select an invertible output encoding by predicting information after readout."""
from dataclasses import dataclass
import numpy as np
from qiskit import QuantumCircuit
from pooled_study import forecast
from simulate import split


@dataclass
class Encoding:
    circuit: QuantumCircuit
    indices: np.ndarray
    signal: np.ndarray
    nodes: tuple
    initial: float
    quality: float


def channel(rates):
    table = np.eye(1)
    for p in rates:
        table = np.kron([[1-p,p],[p,1-p]],table)
    return table


def strength(values):
    slope,center = values[...,0,:], values[...,1,:]
    return ((slope**2)/(center+.02/center.shape[-1])).sum(axis=-1)


def search(values, wires, target, cx, ops, depth=7, width=12):
    """Beam search over hardware edges, including two-bit depolarization."""
    size = values.shape[-1]
    words = np.arange(size)
    rates = [target['measure'][q,].error for q in wires]
    readout = channel(rates)
    initial = values@readout
    base = float(strength(initial))
    best = (base,(),initial)
    edges = [(u,v) for u,v in target['cx'] if u in wires and v in wires]
    if not edges or not depth or max(rates)<.08 or base<1e-14:
        return best,base
    first,second = np.array([(1<<wires.index(u),1<<wires.index(v)) for u,v in edges]).T
    perm = words ^ (np.not_equal(first[:,None]&words,0)*second[:,None])
    # Approximate an edge by a CX followed by two-qubit depolarization.
    errors = np.array([min(1.,4*target['cx'][e].error/3) for e in edges])
    edge_index = np.arange(len(edges))
    bank = values[None]
    paths = [()]
    maps = words[None]
    visited = {words.tobytes()}
    for length in range(1,depth+1):
        raw = bank[:,:,perm].transpose(0,2,1,3)
        mixed = np.zeros_like(raw)
        for flip in [0*first,first,second,first^second]:
            mapped = (words^flip[:,None])
            mixed += raw[:,edge_index,:,mapped.T].transpose(2,1,3,0)
        noisy = raw+errors[None,:,None,None]*(mixed*.25-raw)
        view = noisy.reshape(-1,2,size) @ readout
        penalty = 1+length*(.5/max(1,cx)+.25/max(1,ops))
        value = strength(view)/penalty
        next_bank = []
        next_paths = []
        next_maps = []
        for index in np.argsort(-value,kind='stable'):
            i,j = divmod(index,len(edges))
            code = perm[j,maps[i]]
            key = code.tobytes()
            if key in visited:
                continue
            visited.add(key)
            path = paths[i]+(edges[j],)
            next_bank.append(noisy[i,j])
            next_paths.append(path)
            next_maps.append(code)
            if value[index]>best[0]:
                best = float(value[index]),path,view[index].copy()
            if len(next_bank)==width:
                break
        if not next_bank:
            break
        bank,paths,maps = np.stack(next_bank),next_paths,np.stack(next_maps)
    return best,base


def encode(mapped, path, scale, target, depth=7):
    body, measured = split(mapped)
    # An unused physical wire starts at zero. Exclude any former routing ancilla.
    busy = {body.find_bit(q).index for item in body if item.operation.name!='barrier' for q in item.qubits}
    extra = sorted(set(range(body.num_qubits))-set(measured)-busy)
    wires = measured+extra
    n = 2**len(measured)
    data = np.zeros((2,2**len(wires)))
    data[:,:n] = np.stack(forecast(mapped,path,scale)) @ channel([-.025/.95]*len(measured))
    assert data[1].min()>=-1e-9 and abs(data[0].sum())<1e-7
    cx = body.count_ops().get('cx',0)
    ops = sum(v for k,v in body.count_ops().items() if k!='barrier')
    (quality,nodes,signal),initial = search(data,wires,target,cx,ops,depth)
    code = np.arange(n)
    if not nodes:
        return Encoding(mapped, code, signal.reshape(2,-1,n).sum(1),nodes,initial,quality)
    for u,v in nodes:
        body.cx(u,v)
        code ^= ((code>>wires.index(u))&1)<<wires.index(v)
    assert len(np.unique(code))==n
    result = QuantumCircuit(body.num_qubits,len(wires))
    result.compose(body, inplace=True)
    result.measure(wires,range(len(wires)))
    return Encoding(result, code, signal, nodes, initial, quality)
