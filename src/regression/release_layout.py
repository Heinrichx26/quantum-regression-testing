"""Move a matched pair together. Optimize the calibrated contrast at constant gate cost."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from qiskit import QuantumCircuit
from release_batch import compile_release, charge
from readout_network import channel, strength
from simulate import hardware, split


@lru_cache(None)
def embeddings(device, width, busy, edges):
    target = hardware(device)[0].target
    couplers = set(target['cx'])
    candidates=[]
    for order in permutations(range(width), len(busy)):
        sites=dict(zip(busy,order,strict=True))
        if not all((sites[u],sites[v]) in couplers for u,v in edges):
            continue
        free=iter(sorted(set(range(width))-set(order)))
        mapping=tuple(sites[q] if q in sites else next(free) for q in range(width))
        fidelity=np.prod([1-target['cx'][mapping[u],mapping[v]].error for u,v in edges])
        candidates.append((mapping,fidelity))
    return candidates


def register(circuit):
    return [(op.operation.name,tuple(circuit.find_bit(q).index for q in op.qubits))
            for op in circuit if op.operation.name!='barrier']


def choose(plans,device):
    ref=plans['reflected']
    chip=hardware(device)[0]
    width=ref.arms[0].num_qubits
    ops=[op for arm in ref.arms for op in register(arm)]
    busy=tuple(sorted({w for _,wires in ops for w in wires}))
    edges=tuple(wires for name,wires in ops if name=='cx')
    wires=split(ref.arms[0])[1]
    assert wires==split(ref.arms[1])[1]
    rates=[chip.target['measure'][q,].error for q in range(width)]
    source=channel([rates[q] for q in wires])
    latent=np.linalg.solve(source.T,ref.signal.T).T
    def score(candidate):
        mapping,fidelity=candidate
        errors=[rates[mapping[q]] for q in wires]
        value=float(strength(latent@channel(errors)))
        # Use predicted readout success as a tie breaker on silent contrasts.
        return fidelity*(value+1e-10*np.prod(1-np.array(errors)))
    candidates=embeddings(device,width,busy,edges)
    mapping=max(candidates,key=score)[0]
    readout=channel([rates[mapping[q]] for q in wires])
    transform=np.linalg.solve(source,readout)
    return mapping,transform


def placed(left,right,device):
    plans,symmetry=compile_release(left,right,device)
    if not plans:
        return plans,symmetry
    mapping,transform=choose(plans,device)
    plans={key:plans[key] for key in ('direct','plain','reflected')}
    seen=set()
    for plan in plans.values():
        if id(plan) in seen:
            continue
        seen.add(id(plan))
        before=plan.cost
        new=[]
        for arm in plan.arms:
            routed=QuantumCircuit(arm.num_qubits,arm.num_clbits)
            routed.compose(arm,qubits=list(mapping),inplace=True)
            assert np.array_equal(charge(arm),charge(routed))
            new.append(routed)
        plan.arms=tuple(new)
        plan.signal=plan.signal@transform
        np.testing.assert_array_equal(before,plan.cost)
    return plans,symmetry
