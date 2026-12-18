"""Check analytic bounds on ideal semantics and exercise hidden cancellations under noise."""
import os
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from time import perf_counter
from pathlib import Path
from patch_study import FOLDER, versions, plan, compress, predict, np, pd, OUT, seeds, sha256
from patch_execution import execute_path, ideal
from patch_bound import certify
from projection_test import sample


def challenges(source, job):
    # These operations commute with CX on the respective control and target.
    body = source.remove_final_measurements(inplace=False)
    for gate, wire in [('rz',0),('rx',1)]:
        def apply(t):
            circuit = body.copy()
            getattr(circuit,gate)(.36+t,wire)
            circuit.cx(0,1)
            getattr(circuit,gate)(.71-t,wire)
            circuit.h(0)
            circuit.ry(.39,1)
            circuit.measure_all()
            return circuit
        yield 'commute_'+gate, apply(0.), apply(.12)
    # Opposite phases have the same X marginal. The rest controls a permutation.
    angles = seeds('reflection',*job).uniform(-np.pi,np.pi,body.num_qubits)
    def even(t):
        circuit = body.copy_empty_like()
        circuit.h(0)
        circuit.rz(t,0)
        circuit.h(0)
        for q in range(1,body.num_qubits):
            circuit.ry(angles[q],q)
            circuit.cx(q-1,q)
        circuit.measure_all()
        return circuit
    yield 'reflection',even(-.11),even(.11)


def analyze(job):
    family,width,draw = job
    pairs = list(versions(job))
    cases = [(e,l,r,False) for e,l,r,_ in pairs]
    cases += [(e,l,r,True) for e,l,r in challenges(pairs[0][1],job)]
    records = []
    for edit,left,right,control in cases:
        start = perf_counter()
        raw = plan(left,right)
        direction = predict(raw)
        evidence = certify(raw,direction)
        seconds = perf_counter()-start
        truth = np.stack([ideal(left),ideal(right)])
        tv = abs(truth[1]-truth[0]).sum()/2
        assert evidence['lower'] <= tv+1e-10 and evidence['midpoint'] <= tv+1e-10
        row = dict(program=f'{family}_{width}_{draw}', family=family, width=width, edit=edit, tv=tv,
                   control=control, seconds=seconds, **evidence)
        if control:
            assert tv < 1e-9 and evidence['lower']==0.
            compact = compress(left,right,raw)
            assert len(compact.start)>0
            direct, joint, meta = execute_path(compact,truth)
            rates = {}
            for method,pair in [('direct',direct),('joint',joint)]:
                key = ('hidden',family,width,draw,edit,method)
                result = sample(pair,1024,128,direction,seeds(*key))
                rates[method] = result['combined']
                rates[method+'_tv'] = abs(pair[1]-pair[0]).sum()/2
            row.update(rates,scale=meta['scale'],residual=meta['residual'])
        records.append(row)
    return records


def run(stage):
    table = pd.read_csv(OUT/f'patch_{stage}.csv').query('mode=="joint" & route=="compact"')
    jobs = list(table[['family','width','draw']].drop_duplicates().itertuples(index=False,name=None))
    if stage=='full':
        paths = [Path(__file__),Path(__file__).with_name('patch_bound.py'),FOLDER/'protocol.json',OUT/'patch_full.csv']
        config = dict(ideal='Parity tests of weights one and two. First-order remainder and two-node Gauss refinement.',
                      control='Opposite phases and control or target commutation across a CX. 128 trials, 1024 per arm.',
                      sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})
        lock = FOLDER/'validation_protocol.json'
        if lock.exists():
            assert json.loads(lock.read_text()) == config
        else:
            lock.write_text(json.dumps(config,indent=2))
    with ProcessPoolExecutor(min(6,max(1,(os.cpu_count() or 4)//4))) as pool:
        data=pd.DataFrame(r for group in pool.map(analyze,jobs) for r in group)
    controls=data[data.control]
    assert len(controls)==3*len(jobs)
    cols=['direct','direct_tv','joint','joint_tv','scale','residual']
    base=data[~data.control].drop(columns=cols)
    bounds=base.merge(table[['program','edit','label','combined','ideal_tv']],on=['program','edit'],
                      how='outer',validate='one_to_one')
    assert not bounds.isna().any().any() and not controls.isna().any().any()
    np.testing.assert_allclose(bounds.tv,bounds.ideal_tv,atol=1e-10,rtol=0)
    bounds.to_csv(OUT/f'patch_bound_{stage}.csv',index=False)
    controls.to_csv(OUT/f'hidden_controls_{stage}.csv',index=False)
    print(controls.groupby('edit')[cols].mean().round(7).to_string())
    print(bounds.groupby('label').agg(count=('tv','size'),first=('midpoint',lambda s:(s>0).sum()),
          refined=('lower',lambda s:(s>0).sum()),seconds=('seconds','mean')))
    print(bounds.query('label=="changed"').nsmallest(6,'combined')[['program','edit','tv','lower','combined']])


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
