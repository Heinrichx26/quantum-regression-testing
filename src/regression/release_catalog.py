"""Freeze compiled per-repair experiments independently of the sampling policy."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[name] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import sys
from release_contexts import panels, circuit_pair, SOURCES, FOLDER, DEVICES
from phase_guard import upper_bound, TOLERANCE
from release_batch import compile_release
from release_factorial import distribution
from simulate import ideal
from inputs import OUT, DATA, sha256, np
import pandas as pd

CATALOG = DATA / 'regression' / 'release_catalog'
STUDY = OUT / 'release_catalog'
WORKERS = min(6, max(1, (os.cpu_count() or 4)//4))
BRANCHES = ('direct','plain','reflected')


def write_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def freeze(name, spec, files):
    lock = CATALOG / (name + '_protocol.json')
    spec = dict(spec, sha256={str(f.relative_to(DATA.parent).as_posix()):
                             sha256(f.read_bytes()).hexdigest() for f in files})
    if lock.exists():
        assert json.loads(lock.read_text()) == json.loads(json.dumps(spec))
    else:
        write_json(lock, spec)


def signature(circuit):
    """Hash instructions after placement. A terminal circuit's global phase is immaterial."""
    ops = []
    for item in circuit:
        gate = item.operation
        if gate.name not in ('rz','sx','cx','x','id','barrier','reset','measure'):
            raise ValueError(gate.name)
        ops.append((gate.name,tuple(float(p).hex() for p in gate.params),
                    tuple(circuit.find_bit(w).index for w in item.qubits),
                    tuple(circuit.find_bit(w).index for w in item.clbits)))
    header = (circuit.num_qubits, circuit.num_clbits)
    return sha256(repr((header,ops)).encode()).hexdigest()


def compile_one(job):
    device, package, fix, stage, frame = job
    key = dict(device=device, package=package, fix=fix, panel=stage)
    entries = []
    start = perf_counter()
    for row in frame.itertuples():
        left, right = circuit_pair(package,stage,row)
        bound = upper_bound(left,right)
        plans = {} if bound <= TOLERANCE else compile_release(left,right,device)[0]
        # The benchmark computes labels separately after compilation.
        delta = ideal(right) - ideal(left)
        tv = float(abs(delta).sum()/2)
        assert abs(tv-row.tv)<1e-9 and tv<=bound+1e-9
        assert (tv>1e-10)==(row.label=='changed') and (plans or tv<1e-10)
        meta = dict(value=row.value, flag=row.controlled, basis=row.basis, versions=[row.reference,row.wrong],
                    tv=tv, bound=float(bound), width=left.num_qubits, changed=tv>1e-10)
        choices = {}
        cache = {}
        for method in BRANCHES if plans else ():
            case = plans[method]
            if id(case) not in cache:
                a,b = map(ideal,case.arms)
                residual = float(abs(delta-case.scale*(b-a)).max())
                assert residual<1e-8 and abs(case.scale)>1e-12
                cache[id(case)] = dict(arms=list(map(signature,case.arms)), scale=float(case.scale),
                     signal=case.signal.tolist(), cost=(2*case.cost).tolist(), residual=residual,
                     pair=distribution(case.arms,device).tolist())
            choices[method] = cache[id(case)]
        if choices:
            assert all(c['cost']==choices['direct']['cost'] for c in choices.values())
        entries.append(dict(meta=meta, choices=choices))
    dest = CATALOG / f'{stage}_{package}_{fix}_{device}.json'
    write_json(dest, dict(key=key,entries=entries))
    return {**key,'cases':len(entries),'changed':sum(e['meta']['changed'] for e in entries),
            'active':sum(bool(e['choices']) for e in entries), 'seconds':perf_counter()-start,
            'filename':dest.name,'digest':sha256(dest.read_bytes()).hexdigest(),
            **{m:len({tuple(sorted(e['choices'][m]['arms'])) for e in entries if e['choices']}) for m in BRANCHES}}


def run(stage):
    CATALOG.mkdir(exist_ok=True)
    STUDY.mkdir(exist_ok=True)
    small = stage=='smoke'
    stages = ['smoke'] if small else ['full','fresh_full']
    devices = ['jakarta'] if small else DEVICES
    if not small:
        files = [Path(__file__).with_name(name+'.py') for name in ('release_catalog','phase_guard',
                  'phase_reflection','release_batch','release_factorial','release_contexts','simulate','patch_test')]
        for table,raw in SOURCES.values():
            for tag in stages:
                files += [OUT / f'{table}_{tag}.csv',FOLDER / f'{raw}_{tag}.json']
        freeze('compile', dict(stages=stages, devices=devices, methods=BRANCHES,
               unit='One historical repair on one calibration. Exact post-layout instruction hashes.'), files)
    tasks = [(d,*task) for tag in stages for task in panels(tag) for d in devices]
    with ProcessPoolExecutor(min(WORKERS,len(tasks))) as pool:
        rows = []
        for row in pool.map(compile_one,tasks):
            rows.append(row)
            if len(rows)%12==0:
                print('compiled',len(rows),'of',len(tasks),flush=True)
    table = pd.DataFrame(rows)
    print(table.groupby('panel')[['cases','changed','active',*BRANCHES,'seconds']].sum().to_string())
    assert table.cases.sum()==(73 if small else 913*3)
    table.to_csv(STUDY/f'catalog_{stage}.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
