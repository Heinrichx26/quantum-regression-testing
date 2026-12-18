"""Export new inputs for the eleven release fixes with an angle sweep."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import numpy as np
import pandas as pd
from release_pairs import CASES, CONTROLLED, export, materialize, context, complex_matrix
from release_contexts import SOURCES, FOLDER, matrix_context, cz_context
from verified_versions import target
from pl_releases import RELEASES, export as pennylane_export
from cirq_releases import export as cirq_export
from simulate import ideal
from inputs import OUT


QISKIT = ('mcrz','inverse','identity','dag_roundtrip','router','layers')
PENNYLANE = ('fusion','product','decomposition')
CIRQ = ('cz_shift','matrix_phase')


def save(path, data):
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(data))
        return
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data,indent=2))
    pending.replace(path)


def qiskit_pairs(angles, path):
    calls = defaultdict(list)
    for name in QISKIT:
        for version in CASES[name]:
            calls[version].extend((name,x) for x in angles)
    with ThreadPoolExecutor(3) as pool:
        data = [row for _,batch in pool.map(export,calls.items()) for row in batch]
    save(path,data)
    lookup = {(r['family'],r['value'],r['sdk']):r for r in data}
    for name,x in product(QISKIT,angles):
        old,new = ['2.4.2' if v=='current' else v for v in CASES[name]]
        a,b = lookup[name,x,new],lookup[name,x,old]
        np.testing.assert_allclose(complex_matrix(a['operator']),target(name,x),atol=1e-9,rtol=0)
        for controlled in ([False,True] if name in CONTROLLED else [False]):
            bodies = [materialize(r,controlled) for r in (a,b)]
            for basis in 'XYZ':
                pair = [context(body,name,basis) for body in bodies]
                yield name,x,new,old,controlled,basis,pair


def matrix_pairs(package, angles, path):
    if package=='Cirq':
        old,new = '1.4.1','1.5.0'
        jobs = list(product(CIRQ,angles))
        data = [cirq_export((v,jobs)) for v in (old,new)]
        save(path,data[0]+data[1])
    else:
        old,new = RELEASES
        jobs = list(product(PENNYLANE,angles))
        data = [pennylane_export(v,jobs) for v in (old,new)]
        save(path,data)
    for previous,current in zip(*data,strict=True):
        name,x = previous['program'],previous['value']
        assert previous['version']==old and current['version']==new
        left,right = [complex_matrix(r['actual']) for r in (current,previous)]
        for r in (current,previous):
            np.testing.assert_allclose(left,complex_matrix(r['target']),atol=1e-9,rtol=0)
        make = cz_context if name=='cz_shift' else matrix_context
        for controlled,basis in product((False,True),'XYZ'):
            pair = [make(matrix,controlled,basis) for matrix in (left,right)]
            yield name,x,new,old,controlled,basis,pair


def generate(angles, split):
    files = []
    for package,(table,name) in SOURCES.items():
        path = FOLDER/f'{name}_{split}.json'
        records = qiskit_pairs(angles,path) if package=='Qiskit' else matrix_pairs(package,angles,path)
        rows = []
        for fix,x,new,old,controlled,basis,(a,b) in records:
            distance = abs(ideal(a)-ideal(b)).sum()/2
            label = 'changed' if distance>1e-8 else 'same_output'
            rows.append(dict(program=fix,value=x,reference=new,wrong=old,controlled=controlled,
                             basis=basis,tv=distance,label=label))
        frame = pd.DataFrame(rows)
        known = pd.read_csv(OUT/f'{table}_full.csv')
        assert not set(frame.value).intersection(known.value)
        if package=='Cirq':
            frame = frame.rename(columns={'controlled':'context_flag'})
        target_file = OUT/f'{table}_{split}.csv'
        pending = target_file.with_suffix('.partial')
        frame.to_csv(pending,index=False)
        pending.replace(target_file)
        files.extend([path,target_file])
        print(package,len(frame),flush=True)
    return files
