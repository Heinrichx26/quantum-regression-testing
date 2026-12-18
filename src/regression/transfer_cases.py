"""New parameter bindings and equal-output curves with nonzero midpoint slopes."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from suite_budget_study import (np, pd, seeds, OUT, FOLDER, CACHE, sha256, circuits, restore,
                                plan, compress, information, prepare, evaluate, ideal, allocate, panel)
from inputs import QuantumCircuit


def curve(job):
    _, width, _ = job
    rng = seeds('level_curve', *job)
    a, b = rng.uniform(.48, .82, 2)
    c = a + rng.uniform(.24, .45)
    d = np.arccos(np.sin(a)*np.cos(b)/np.sin(c))
    spectator = rng.uniform(-np.pi,np.pi,width-2)

    def make(x,y):
        circuit = QuantumCircuit(width)
        circuit.ry(x,0)
        circuit.cx(0,1)
        circuit.rz(y,0)
        circuit.cx(0,1)
        circuit.ry(np.pi/2,0)
        for q, value in enumerate(spectator,2):
            circuit.ry(value,q)
            circuit.cx(0,q)
        circuit.measure_all()
        return circuit
    # The probability of bit zero being one equals (1+sin(x)*cos(y))/2.
    # The two endpoints match while the straight segment leaves the level set.
    return make(a,b), make(c,d)


def candidates(job):
    yield from circuits(job)
    yield 'curve', *curve(job)


def design(job):
    family, width, draw = job
    program = '_'.join(map(str, job))
    output = []
    for edit, left, right in candidates(job):
        row = dict(device='lagos', family=family, width=width, draw=draw, program=program, edit=edit)
        raw = plan(left,right)
        path = compress(left,right,raw)
        test = prepare(left,right)
        truth = np.stack([ideal(left),ideal(right)])
        tv = abs(truth[1]-truth[0]).sum()/2
        row.update(ideal_tv=tv,label='changed' if tv>1e-8 else 'same_output')
        if not test.per_arm:
            assert tv < 1e-9 and not len(path.start)
            output.append(dict(**row, settings=0, cx=0, ops=0, scale=0., info=0., residual=0.,
                               observed_tv=0., file='none',digest='none',cache_digest='none'))
            continue
        assert test.direction and test.per_arm == 1024 and not test.margin
        name = f'lagos_{program}_{edit}'
        file = CACHE/(name+'.qpy')
        mapped = restore(file,path,'lagos')
        cx = mapped.count_ops().get('cx',0)
        ops = sum(n for g,n in mapped.count_ops().items() if g not in ('measure','barrier'))
        info = information(raw,test.scale,cx)
        if edit == 'curve':
            assert tv < 1e-9 and info > 1e-12
        points = np.vstack([path.start,path.stop,test.pairs.reshape(-1,len(path.start))])
        np.testing.assert_allclose(truth, [ideal(mapped.assign_parameters(x)) for x in points[:2]],
                                   rtol=0, atol=1e-9)
        cache = CACHE/(name+'.npz')
        if not cache.exists():
            table = evaluate(mapped,points,'lagos')
            pair = np.einsum('s,sij->ij',test.weights,table[2:].reshape(-1,2,table.shape[-1]))
            with cache.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f, pair=pair, direct=table[:2], digest=sha256(file.read_bytes()).hexdigest())
            cache.with_suffix('.part').replace(cache)
        digest = sha256(file.read_bytes()).hexdigest()
        with np.load(cache) as saved:
            assert str(saved['digest']) == digest
            pair, direct = saved['pair'], saved['direct']
        residual = abs(direct[1]-direct[0]-test.scale*(pair[1]-pair[0])).max()
        assert residual < 1e-8
        output.append(dict(**row, settings=len(test.weights)*2,cx=cx,ops=ops,scale=test.scale,
                           info=info,observed_tv=abs(pair[1]-pair[0]).sum()/2,residual=residual,
                           file=file.relative_to(FOLDER).as_posix(),digest=digest,
                           cache_digest=sha256(cache.read_bytes()).hexdigest()))
    return output


def freeze(jobs):
    files = [Path(__file__), FOLDER/'pooled_protocol.json']
    spec = dict(jobs=jobs,device='FakeLagosV2',new_control='constant sin(a) cos(b), nonzero midpoint slope',
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/'transfer_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text()) == json.loads(json.dumps(spec))
    else:
        lock.write_text(json.dumps(spec,indent=2))


def run(stage):
    smoke = stage=='smoke'
    jobs = [(f,6,-137) for f,_,_ in panel(True)] if smoke else [(f,w,d+160) for f,w,d in panel(False)]
    if not smoke:
        freeze(jobs)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(min(5,max(1,(os.cpu_count() or 4)//4))) as pool:
        for i, records in enumerate(pool.map(design,jobs),1):
            rows.extend(records)
            if i%25==0:
                print(i,len(jobs),round(perf_counter()-start,1),flush=True)
    data = pd.DataFrame(rows)
    usage = allocate(data)
    assert not data.duplicated(['program','edit']).any() and not data.isna().any().any()
    data.to_csv(OUT/f'transfer_{stage}.csv', index=False)
    usage.to_csv(OUT/f'transfer_usage_{stage}.csv', index=False)
    print(data.groupby(['edit','label'])[['ideal_tv','observed_tv','info','settings','n']].mean().round(7))
    print('Largest error', data.residual.max())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
