"""Measure client-visible changes and integration-test predictions on each software repair."""
from release_catalog import CATALOG, STUDY, freeze, panels, Path, pd, np, sys, json
from downstream_qpe import downstream, matrices
from release_contexts import complex_matrix
from additional_releases import ADDED, FIXES
from client_impact import phase_relation, operator_bound, predict, certified_mode
from qdoctor_adapter import suite, wrap, oracle, THRESHOLD_JSD, ROOT, REVISION
from qiskit.quantum_info import Operator
from simulate import ideal
from inputs import QuantumCircuit, seeds


def corpus(smoke):
    for tag in (['smoke'] if smoke else ['full','fresh_full']):
        for package,fix,stage,group in panels(tag):
            for row in group.drop_duplicates('value').itertuples():
                yield tag,package,fix,row.value,matrices(package,stage,row)
    raw=json.loads((ADDED/('matrices_smoke.json' if smoke else 'matrices_full.json')).read_bytes())
    lookup={(v,row['fix'],row['value']):complex_matrix(row['actual']) for v,b in raw.items() for row in b}
    for name,(old,new,_) in FIXES.items():
        for rec in raw[old]:
            if rec['fix']==name:
                x=rec['value']
                yield 'additional','Qiskit',name,x,[lookup[v,name,x] for v in (new,old)]


def probes(pair,seed,controlled):
    n=len(pair[0]).bit_length()-1
    programs=[]
    for op in pair:
        circuit=QuantumCircuit(n+int(controlled))
        if controlled:
            matrix=np.eye(2*len(op),dtype=complex)
            matrix[1::2,1::2]=op
        else:
            matrix=op
        circuit.unitary(matrix,circuit.qubits)
        programs.append(circuit)
    tests=suite(*programs,seed)
    scores=[]
    distances=[]
    for case in tests:
        a,b=[ideal(wrap(case,p)) for p in programs]
        scores.append(oracle(case,a,b))
        distances.append(abs(a-b).sum()/2)
    return max(scores),max(distances)


def evaluate(job,smoke):
    tag,package,fix,x,pair=job
    key=(tag,package,fix,x)
    seed=int(seeds('release_qdoctor',*key).integers(2**31))
    native,visible=probes(pair,seed,False)
    controlled,ctrl_visible=probes(pair,seed,True)
    left,right=pair
    phase,residual=phase_relation(left,right)
    equiv=Operator(left).equiv(Operator(right),rtol=1e-9,atol=1e-9)
    assert equiv==(phase is not None)
    changed=abs(left-right).max()>1e-9
    if equiv:
        assert visible<1e-9
    meta=dict(panel=tag,package=package,fix=fix,value=x,changed=changed,equiv=equiv,
              phase=np.nan if phase is None else phase,residual=residual,doctor=native>THRESHOLD_JSD,doctor_tv=visible,
              controlled=controlled>THRESHOLD_JSD,controlled_tv=ctrl_visible)
    for precision in ([3] if smoke else [2,3,5]):
        cells=2**precision
        base=downstream(left,precision)[0]
        if equiv:
            shifted=downstream(left*np.exp(-1j*np.pi/cells),precision)[0]
            forecast=predict(base,shifted,phase)
            offset=phase*cells/(2*np.pi)
            nearest=np.roll(base,round(offset),axis=1)
            lo=int(np.floor(offset))
            fraction=offset-lo
            linear=(1-fraction)*np.roll(base,lo,axis=1)+fraction*np.roll(base,lo+1,axis=1)
            bound=operator_bound(phase,residual,cells)
        actual=downstream(right,precision)[0]
        dist=abs(base-actual).sum(1)/2
        gap=np.minimum(*[np.diff(np.sort(t,axis=1)[:,-2:]).ravel() for t in (base,actual)])
        unique=gap>1e-9
        flip=unique&(actual.argmax(1)!=base.argmax(1))
        record=pd.DataFrame(dict(**meta,precision=precision,state=np.arange(len(base)),distance=dist,
                            mode_change=flip,unique=unique,visible=dist>1e-9))
        if equiv:
            assert (dist<=bound+1e-8).all() and abs(forecast-actual).max()<1e-8
            record['upper']=bound
            for name,estimate in [('nearest',nearest),('linear',linear),('transport',forecast)]:
                record[name+'_error']=abs(estimate-actual).sum(1)/2
                record[name+'_miss']=unique&(estimate.argmax(1)!=actual.argmax(1))
            if precision==3:
                count=16 if smoke else 256
                for budget in [512,2048,8192]:
                    rng=seeds('client_histograms',*key,budget)
                    freq=[np.stack([rng.multinomial(budget,r/r.sum(),count) for r in table],axis=1)/budget
                          for table in [base,shifted]]
                    first,last,ok=certified_mode(*freq,phase,budget,.05/len(base),residual)
                    wrong=(first!=base.argmax(1)) | (last!=actual.argmax(1)) | ~unique
                    record[f'certified_{budget}']=ok.sum(0)
                    record[f'wrong_{budget}']=(ok&wrong).sum(0)
        yield record


def run(stage):
    smoke=stage=='smoke'
    if not smoke:
        files=[Path(__file__).with_name(n+'.py') for n in ('impact_study','client_impact','qdoctor_adapter',
               'downstream_qpe','additional_releases')]
        files+=[ADDED/'matrices_full.json',CATALOG/'compile_protocol.json',CATALOG/'additional_protocol.json']
        files+=[ROOT/'examples'/f for f in ['run_doctor_q_framework.py','doctor_q_bell_phase_example.py']]
        freeze('impact',dict(primary=3,precisions=[2,3,5],shots=[512,2048,8192],repetitions=256,
               scope='All available inputs and all exported matrices. Propagation when scalar relation holds.',
               baseline='Five published QDoctor probe rotations on native and controlled units, exact probabilities. '
                        'Also compare single-grid shifts and interpolation. Ties excluded for mode accuracy.',
               revision=REVISION,threshold=THRESHOLD_JSD),files)
    records=pd.concat([r for job in corpus(smoke) for r in evaluate(job,smoke)],ignore_index=True)
    records.to_csv(STUDY/f'impact_{stage}.csv',index=False)
    sub=records.query('precision==3 and equiv and changed')
    print(sub.groupby('panel')[['visible','mode_change','unique','doctor','controlled','linear_miss',
          'transport_miss','certified_2048','wrong_2048']].sum().to_string())
    print('Max residuals',records.groupby('precision').transport_error.max().to_dict())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
