"""Export a common Hamiltonian workload with an identity term from one SDK."""
from versions import version, qiskit, np, SparsePauliOp, PauliEvolutionGate, sys, json


def model(family,width,offset):
    terms=[('I',[0],offset)]
    couplings={'ising':[('ZZ',1.)], 'heisenberg':[('XX',.5),('YY',.5),('ZZ',.8)],
               'dimer':[('XX',.7),('ZZ',1.)]}[family]
    for label,scale in couplings:
        for i in range(width-1):
            weight=scale*(1.5 if family=='dimer' and i%2==0 else 1.)
            terms.append((label,[i,i+1],weight))
    terms.extend(('X',[i],.35) for i in range(width))
    return SparsePauliOp.from_sparse_list(terms,num_qubits=width)


def export(family,width,offset):
    qc=PauliEvolutionGate(model(family,width,offset),time=.125).definition
    gates=[]
    for inst in qc:
        params=[float(x) for x in inst.operation.params]
        gates.append((inst.operation.name,[qc.find_bit(q).index for q in inst.qubits],params))
    return dict(sdk=qiskit.__version__,family=family,width=width,offset=offset,
                phase=float(qc.global_phase),gates=gates)


if __name__=='__main__':
    assert version=='current' or version==qiskit.__version__
    print(json.dumps([export(*job) for job in json.load(sys.stdin)]))
