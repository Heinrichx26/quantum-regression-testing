"""Replay five release-note failures. Check the two endpoints against actual unitaries."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import sys
import subprocess
from pathlib import Path
from angle_sim import simulate_site, FOLDER, json, np, bind, OUT
from angle_cases import Template, ANGLE, QuantumCircuit
from angle_trials import trials
from qiskit.quantum_info import Operator
import pandas as pd


RELEASES={'mcrz':('0.23.3','0.24.2'), 'inverse':('0.45.0','current'),
          'sxdg':('2.5.0','2.6.2'), 'identity':('1.3.1','current'),
          'LieTrotter':('2.6.2','current'), 'SuzukiTrotter':('2.6.2','current'), 'QDrift':('2.6.2','current')}


def execute(job):
    version,cases=job
    result=subprocess.run([sys.executable,str(Path(__file__).with_name('versions.py')),version],
                          input=json.dumps(cases),capture_output=True,text=True)
    if result.returncode:
        raise ValueError(result.stderr)
    return version,json.loads(result.stdout)


def extract(smoke):
    runs=defaultdict(list)
    for name,versions in RELEASES.items():
        values=[.3] if smoke else [.01,.05,.1,.3,.6,np.pi/2,np.pi]
        if name=='sxdg':
            values=[0.]
        if name in ('SuzukiTrotter','QDrift'):
            values=[.3]
        for version in versions:
            runs[version].extend((name,x) for x in values)
    with ThreadPoolExecutor(4) as pool:
        records=dict(pool.map(execute,runs.items()))
    (FOLDER/('defect_smoke.json' if smoke else 'defects.json')).write_text(json.dumps(records,indent=2))
    return {(version,e['family'],e['value']):np.array(e['operator'][0])+1j*np.array(e['operator'][1])
            for version,data in records.items() for e in data}


def reduction(name,value,bad,ref):
    if name=='mcrz':
        body=QuantumCircuit(3)
        body.mcrz(value,[0,1],2)
        body.cp(ANGLE,0,1)
        angles=(0.,value/2)
    elif name=='inverse':
        body=QuantumCircuit(1)
        body.rz(ANGLE,0)
        angles=(value,0.)
    elif name=='identity':
        # Turn the previously global phase into a relative phase by control.
        bad,ref=(np.diag([1.,u[0,0],1.,u[1,1]]) for u in (bad,ref))
        body=QuantumCircuit(2)
        body.p(ANGLE,0)
        angles=(-value,-2*value)
    elif name=='sxdg':
        body=QuantumCircuit(2)
        body.sx(0)
        body.rx(ANGLE,1)
        angles=(np.pi,0.)
    else:
        body=QuantumCircuit(1)
        body.rx(ANGLE,0)
        angles=(2*value,4*value)
    for u,a in zip((ref,bad),angles):
        if not Operator(u).equiv(Operator(bind(body,a)),atol=1e-10,rtol=1e-10):
            raise ValueError((name,value,u))
    return body,angles


def contexts(name,body):
    if name=='sxdg':
        yield 'reported',body.measure_all(inplace=False)
        return
    for context in ('Z','Y','X'):
        circuit=QuantumCircuit(body.num_qubits)
        if name in ('inverse','mcrz','identity'):
            circuit.h(0)
            if name=='mcrz':
                circuit.x(1)
        circuit.compose(body,inplace=True)
        if context=='Y':
            circuit.sdg(0)
        if context!='Z':
            circuit.h(0)
        circuit.measure_all()
        yield context,circuit


def evaluate(smoke):
    records=extract(smoke)
    meta, payload=[],{}
    for (version,name,value),bad in records.items():
        wrong,reference=RELEASES[name]
        if version!=wrong:
            continue
        ref=records[reference,name,value]
        body,angles=reduction(name,value,bad,ref)
        defect=name if name in ('mcrz','inverse','sxdg','identity') else 'atomic_evolution'
        for context,circuit in contexts(name,body):
            template=Template('Qiskit',name,[circuit],{context:angles})
            row,matrices=next(simulate_site(defect,template))
            row.update(value=value,wrong=wrong,reference=reference,
                       identical_unitary=Operator(ref).equiv(Operator(bad)))
            payload.update({f'{len(meta)}_{k}':v for k,v in matrices.items()})
            meta.append(row)
    stage='smoke' if smoke else 'full'
    np.savez_compressed(FOLDER/f'{stage}_releases.npz',meta=json.dumps(meta),**payload)
    data=pd.DataFrame(trials(stage,'releases',32 if smoke else 128))
    data.to_csv(OUT/f'angle_{stage}_releases.csv.gz',index=False)
    print(data.query('setting=="switch" & method=="bet" & cap==1024').groupby(
        ['program','label','mode']).alarm.mean().unstack().round(4))


if __name__=='__main__':
    evaluate(sys.argv[1]=='smoke')
