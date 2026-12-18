"""Study actual release outputs, keeping structural mismatches on the direct path."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from angle_sim import FOLDER, DEVICES, simulate_site, bind
from angle_cases import Template
from defects import RELEASES
from detect_edit import detect
from simulate import execute, ideal
from local_phase import local_phase
from inputs import OUT, QuantumCircuit, np, seeds
from paired import monitor, streams
from qiskit.quantum_info import Operator


CASES = {name: versions for name, versions in RELEASES.items()
         if name not in ('SuzukiTrotter','QDrift')}
CASES.update({key: ('current','2.6.2') for key in ['dag_roundtrip','router','layers','phase_run']})
CONTROLLED = {'identity','dag_roundtrip','router','layers','phase_run'}


def export(job):
    version, examples = job
    entry = Path(__file__).with_name('export_release.py')
    proc = subprocess.run([sys.executable, str(entry), version], input=json.dumps(examples),
                          text=True, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr)
    return version, json.loads(proc.stdout)


def collect(smoke):
    jobs = defaultdict(list)
    for case, versions in CASES.items():
        levels = [.3] if smoke else [.01,.05,.1,.3,.6,np.pi/2,np.pi]
        if case in ('phase_run','sxdg'):
            levels = [0.]
        for version in versions:
            jobs[version].extend((case,x) for x in levels)
    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(export,jobs.items()))
    assert all(x['sdk']=='2.4.2' for x in data['current'])
    return {(x['family'],x['value'],v):x for v, runs in data.items() for x in runs}


def complex_matrix(pair):
    return np.array(pair[0])+1j*np.array(pair[1])


def materialize(item, controlled):
    body = QuantumCircuit(item['qubits'])
    for name, wires, params in item['operations']:
        if name=='unitary':
            body.unitary(complex_matrix(params),wires)
        else:
            getattr(body,name)(*params,*wires)
    actual = complex_matrix(item['operator'])
    assert np.allclose(np.exp(1j*item['phase'])*Operator(body).data,actual,atol=1e-10,rtol=0)
    if not controlled:
        return body
    wrapper = QuantumCircuit(body.num_qubits+1)
    wrapper.p(item['phase'],0)
    for inst in body:
        wires = [1+body.find_bit(q).index for q in inst.qubits]
        wrapper.append(inst.operation.control(), [0,*wires])
    expected = np.eye(2*len(actual), dtype=complex)
    expected[1::2,1::2] = actual
    assert np.allclose(Operator(wrapper).data,expected,atol=1e-10,rtol=0)
    return wrapper


def context(body, case, basis):
    circuit = QuantumCircuit(body.num_qubits)
    if case in CONTROLLED or case in ('inverse','mcrz'):
        circuit.h(0)
        if case=='mcrz':
            circuit.x(1)
    circuit.compose(body,inplace=True)
    if basis=='Y':
        circuit.sdg(0)
    if basis in ('Y','X'):
        circuit.h(0)
    circuit.measure_all()
    return circuit


def no_zeros(qc):
    filtered = qc.copy_empty_like()
    for op in qc:
        if op.operation.name in ['rx','ry','rz','p'] and op.operation.params[0]==0:
            continue
        filtered.append(op.operation,op.qubits,op.clbits)
    return filtered


def score(pairs, key, repeats):
    stream = streams(pairs,np.arange(1),seeds('release_draw',*key),repeats,[(d,d) for d in DEVICES])
    for method,cap,flags,when in monitor(stream,seeds('release_match',*key),repeats,1):
        if cap==1024 and method=='bet':
            return flags.mean(),2*when.mean()


def compare(pair, key, repeats, align):
    raw = detect(*pair)
    plan = raw or detect(*map(no_zeros,pair))
    phase = local_phase(*pair) if align and plan is None else None
    plan = plan or phase
    route = 'direct'
    if plan and 0<plan.settings()[0]<1:
        route = 'probe' if raw else 'probe_after_zero_elimination'
        if phase:
            route = 'local_phase'
        template = Template('release',key[0],[plan.circuit],{'pair':(plan.start,plan.stop)},plan.occurrences)
        info, data = next(simulate_site(key[0],template))
        assert all(np.allclose(ideal(original),ideal(bind(plan.circuit,angle)),rtol=0,atol=1e-9)
                   for original,angle in zip(pair,(plan.start,plan.stop)))
        if info['tested']:
            direct,probe = [score({d:data[mode+'_'+d] for d in DEVICES},(*key,mode),repeats)
                             for mode in ['direct','probe']]
        else:
            direct = probe = (0.,0.)
    else:
        probs = {d:execute(pair,d,False)[0][:,None] for d in DEVICES}
        direct = probe = score(probs,key,repeats)
    tv = abs(ideal(pair[0])-ideal(pair[1])).sum()/2
    label = 'changed' if tv>1e-8 else 'same_output'
    return dict(route=route, label=label, tv=tv, before=direct[0], after=probe[0],
                shots_before=direct[1],shots_after=probe[1])


def run(smoke,align):
    records = collect(smoke)
    stage = 'smoke' if smoke else 'full'
    (FOLDER/f'release_ops_{stage}.json').write_text(json.dumps(list(records.values()),indent=2))
    rows = []
    for (case,x,version),bad in records.items():
        wrong, trusted = CASES[case]
        if version!=wrong:
            continue
        ref = records[case,x,trusted]
        for controlled in ([True,False] if case in CONTROLLED else [False]):
            bodies = [materialize(item,controlled) for item in [ref,bad]]
            bases = ['Z'] if case=='sxdg' else ['X','Y','Z']
            for basis in bases:
                pair = [context(body,case,basis) for body in bodies]
                key = case,x,controlled,basis
                result = compare(pair,key,32 if smoke else 128,align)
                if case in CONTROLLED and not controlled:
                    assert result['label']=='same_output'
                rows.append(dict(program=case, value=x, controlled=controlled, basis=basis,
                                 wrong=bad['sdk'], reference=ref['sdk'], **result))
    frame = pd.DataFrame(rows)
    assert not frame.isna().any().any()
    if align:
        original = pd.read_csv(OUT/f'release_routing_{stage}.csv')
        keys = ['program','value','basis','controlled','wrong','reference','label','tv']
        pd.testing.assert_frame_equal(original[keys],frame[keys])
        assert np.allclose(frame.loc[frame.route!='local_phase','after'],original.loc[frame.route!='local_phase','after'])
        frame['original_direct'] = original.before
        frame['original_routing'] = original.after
    setting = 'aligned' if align else 'routing'
    frame.to_csv(OUT/f'release_{setting}_{stage}.csv',index=False)
    print(frame.groupby(['program','label']).agg(cases=('tv','size'),before=('before','mean'),
          after=('after','mean'),routed=('route',lambda x:(x!='direct').sum())).round(4))
    print(frame.groupby('label')[['before','after','shots_before','shots_after']].mean())


if __name__=='__main__':
    run(sys.argv[1]=='smoke','--align' in sys.argv)
