"""Replay every released unitary in Qiskit's phase-estimation library routine."""
from release_catalog import (freeze, CATALOG, STUDY, panels, FOLDER, SOURCES, OUT, np, pd, Path)
from release_contexts import exports, complex_matrix
from qiskit.circuit.library import phase_estimation, UnitaryGate
from qiskit.quantum_info import Operator, Statevector
import qiskit
import sys


def matrices(package,stage,row):
    table=exports(package,stage)
    key='operator' if package=='Qiskit' else 'actual'
    return [complex_matrix(table[row.program,row.value,v][key]) for v in (row.reference,row.wrong)]


def downstream(matrix, precision):
    """Use each computational input and the equal superposition. Check by Fourier inversion."""
    size=len(matrix)
    states=np.column_stack([np.eye(size), np.ones(size)/np.sqrt(size)])
    count=2**precision
    circuit=phase_estimation(precision,UnitaryGate(matrix))
    outputs=[]
    for state in states.T:
        psi=Statevector(np.kron(state,np.eye(1,count)[0]))
        outputs.append(psi.evolve(circuit).probabilities(qargs=list(reversed(range(precision)))))
    powers=[states]
    for _ in range(1,count):
        powers.append(matrix@powers[-1])
    analytical=(abs(np.fft.fft(powers,axis=0)/count)**2).sum(axis=1).T
    residual=float(abs(outputs-analytical).max())
    assert residual<1e-8
    return np.array(outputs),residual


def observe(task,precision):
    package,fix,stage,group=task
    for row in group.drop_duplicates('value').itertuples():
        left,right=matrices(package,stage,row)
        scalar=np.trace(left.conj().T@right)/len(left)
        equivalent=Operator(left).equiv(Operator(right),rtol=1e-10,atol=1e-10)
        assert equivalent==(abs(left*scalar-right).max()<1e-9)
        a,ax=downstream(left,precision)
        b,bx=downstream(right,precision)
        changed=abs(right-left).max()>1e-9
        tv=abs(a-b).sum(axis=1)/2
        for i,distance in enumerate(tv):
            # A mode change only counts when the maximizers are unique on both sides.
            gap=min(np.diff(np.sort(dist)[-2:])[0] for dist in [a[i],b[i]])
            unique=gap>1e-9
            yield dict(panel=stage,package=package,fix=fix,value=row.value,version=row.wrong,
                  reference=row.reference,precision=precision,width=len(left).bit_length()-1,
                  input=str(i) if i<len(left) else 'plus',operator_change=changed,equiv=equivalent,
                  scalar_change=changed and equivalent,phase=float(np.angle(scalar)) if equivalent else None,
                  distance=distance,visible=distance>1e-9,unique=unique,reference_mode=a[i].argmax(),
                  old_mode=b[i].argmax(),mode_change=unique and a[i].argmax()!=b[i].argmax(),
                  residual=max(ax,bx))


def run(stage):
    smoke=stage=='smoke'
    stages=['smoke'] if smoke else ['full','fresh_full']
    precisions=[3] if smoke else [2,3,5]
    if not smoke:
        freeze('client',dict(software=qiskit.__version__,client='qiskit.circuit.library.phase_estimation',
             primary=3,precision=precisions,inputs='all basis states plus the uniform superposition',
             metric='ideal marginal TV and changed unique mode. Count distinct fixes and argument values.',
             controls='exact matrix and equivalence up to phase. Independent DFT verification.'),
             [Path(__file__),Path(__file__).with_name('release_contexts.py'),CATALOG/'compile_protocol.json'])
    table=pd.DataFrame(row for tag in stages for task in panels(tag) for n in precisions for row in observe(task,n))
    print(table.groupby(['panel','precision']).agg({'fix':'nunique','input':'size','visible':'sum',
        'unique':'sum','mode_change':'sum','residual':'max'}).to_string())
    summary=table.query('precision==3').groupby(['panel','fix','value'])[
         ['operator_change','equiv','scalar_change','visible','distance','mode_change']].max()
    print(summary.groupby('panel').sum().to_string())
    print(summary.groupby(['panel','fix']).max().groupby('panel').sum().to_string())
    table.to_csv(STUDY/f'client_{stage}.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
