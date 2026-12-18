"""Context-level familywise tests of released versions under three noise models."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from release_contexts import panels, circuit_pair, DEVICES, FOLDER, np, pd
from release_batch import compile_release, strength
from simulate import ideal, hardware, split, normalize
from inputs import OUT, seeds, sha256
from factorial_study import allocate, looks, compare
from suite_controller import SequentialTest
from controller_study import holm, check
from scipy.stats import hypergeom


METHODS = ('direct','plain','network','reflected','joint')


def distribution(arms,device):
    _,noise,simulator = hardware(device)
    bodies,channels = [],[]
    for circuit in arms:
        body,wires = split(circuit)
        body.save_probabilities(wires)
        bodies.append(body)
        matrix = np.eye(1)
        for wire in wires:
            matrix = np.kron(noise._local_readout_errors[wire,].probabilities,matrix)
        channels.append(matrix)
    result = simulator.run(bodies,shots=1,seed_simulator=19764).result()
    return normalize([result.data(i)['probabilities'] @ matrix for i,matrix in enumerate(channels)])


def prepare_cases(job):
    device,package,fix,stage,frame = job
    rows = []
    for row in frame.itertuples():
        left,right = circuit_pair(package,stage,row)
        cases,symmetry = compile_release(left,right,device)
        delta = ideal(right)-ideal(left)
        assert abs(abs(delta).sum()/2-row.tv)<1e-9
        meta = dict(device=device,program=package+'/'+fix,value=row.value,controlled=row.controlled,
                    basis=row.basis,label=row.label,tv=row.tv,active=bool(cases),reflection=bool(symmetry))
        outputs = {}
        memo = {}
        for method,case in cases.items():
            if id(case) not in memo:
                a,b = [ideal(circuit) for circuit in case.arms]
                residual = abs(delta-case.scale*(b-a)[case.indices]).max()
                assert residual<1e-8 and abs(a[case.indices].sum()-1)<1e-9 and abs(b[case.indices].sum()-1)<1e-9
                pair = distribution(case.arms,device)
                memo[id(case)] = dict(pair=pair,signal=case.signal,cost=case.cost*2,base=case.base_cost*2,
                                      scale=case.scale,residual=residual)
            outputs[method] = memo[id(case)]
        if not cases:
            assert row.label=='same_output'
        else:
            direct = outputs['direct']['pair']
            for method in ('plain','reflected'):
                candidate = outputs[method]
                a,b = candidate['pair']
                residual = abs(direct[1]-direct[0]-candidate['scale']*(b-a)).sum()/2
                meta[method+'_noisy_error'] = residual
                if method=='plain':
                    assert residual<1e-8
        rows.append((meta,outputs))
    return rows


def replay(config,device,repeats,rerun):
    k = len(config)
    size = np.array([float(strength(c['signal'])) for c in config])
    cuts,extend = allocate(size/2,size,True)
    costs = np.stack([c['cost'] for c in config]).astype(int)
    limits = 1024*np.stack([c['base'] for c in config]).astype(int).sum(0)
    pairs = [c['pair'][[0,0]] if rerun else c['pair'] for c in config]
    tests = [SequentialTest(c['signal'],cut,repeats) for c,cut in zip(config,cuts,strict=True)]
    rngs = [seeds('phase_stream',device,i,rerun) for i in range(k)]
    used = np.zeros((repeats,k),dtype=int)
    hit = np.zeros_like(used,dtype=bool)
    last = 0
    for current in looks(k):
        step = current-last
        demand = np.zeros((repeats,4),dtype=int)
        for test,cost in zip(tests,costs,strict=True):
            demand[test.active] += step*cost
        live = ((demand+used@costs)<=limits).all(axis=1) & (demand[:,0]>0)
        if not live.any():
            break
        for i,test in enumerate(tests):
            selected = test.active[live[test.active]]
            test.active = selected
            if not len(selected):
                continue
            counts = [rngs[i].multinomial(step,p,len(selected)) for p in pairs[i]]
            positive,_ = test.observe(*counts)
            used[selected,i] += step
            hit[selected,i] = positive
            if not extend[i]:
                test.active = np.empty(0,int)
        last = current
    charges = used@costs
    assert (charges<=limits).all() and (used>0).all()
    return hit,2*used,charges,limits,1/cuts


def fixed(config,device,repeats,rerun):
    values = []
    for i,c in enumerate(config):
        rng = seeds('phase_fixed',device,i,rerun)
        pair = c['pair'][[0,0]] if rerun else c['pair']
        region = c['signal'][0]>0
        x,y = [rng.binomial(1024,np.clip(p[region].sum(),0.,1.),repeats) for p in pair]
        values.append(hypergeom.sf(y-1,2048,x+y,1024))
    return holm(np.column_stack(values))


def simulate(task):
    device,rows,repeats = task
    active = [(meta,tests) for meta,tests in rows if tests]
    records = pd.DataFrame(meta for meta,_ in rows)
    flags = records.active
    positive = records.loc[flags,'label'].to_numpy()=='changed'
    logs = []
    for method in METHODS:
        config = [tests[method] for _,tests in active]
        for field in ('scale','residual'):
            records.loc[flags,method+'_'+field] = [c[field] for c in config]
        for rerun in (False,True):
            hit,spent,charges,limits,alpha = replay(config,device,repeats,rerun)
            prefix = 'rerun_' if rerun else ''
            nulls = ~positive | rerun
            log = pd.DataFrame(dict(device=device,repeat=np.arange(repeats),method=method,rerun=rerun,
                                    any_false=hit[:,nulls].any(1),miss=(~hit[:,~nulls]).sum(1)))
            for j,key in enumerate(('shot','cx','gate','bit')):
                log[key] = charges[:,j]
                log[key+'_limit'] = limits[j]
                records.loc[flags,method+'_'+key+'_cost'] = [c['cost'][j]/2 for c in config]
            assert np.isclose(alpha.sum(),.05)
            records.loc[flags,prefix+method] = hit.mean(0)
            records.loc[flags,prefix+method+'_shots'] = spent.mean(0)
            records.loc[flags,method+'_alpha'] = alpha
            if method in ('plain','direct'):
                decisions = fixed(config,device,repeats,rerun)
                records.loc[flags,prefix+method+'_holm'] = decisions.mean(0)
            logs.append(log)
    return records.fillna(0),pd.concat(logs,ignore_index=True)


def effects(table):
    for device,block in [('all',table),*table.groupby('device')]:
        for label,group in block.groupby('label'):
            frame = group.groupby('program').mean(numeric_only=True).reset_index()
            for before,after in [('direct','joint'),('plain','joint'),('plain','reflected'),('network','joint'),
                                 ('reflected','joint'),('direct_holm','joint'),('plain_holm','joint')]:
                yield dict(device=device,label=label,reference=before,target=after,cases=len(group),
                           **compare(frame,before,after))


def freeze(repeats):
    files = [Path(__file__).with_name(name+'.py') for name in
             ('phase_reflection','release_batch','release_factorial','release_contexts','suite_controller',
              'factorial_study','readout_network','patch_test','simulate')]
    files += [FOLDER/'phase_protocol.json',FOLDER.parent/'patch'/'stream_protocol.json']
    spec = dict(devices=DEVICES,repeats=repeats,
                primary='Context-level power averaged by repair. All released contexts in one family per device. '
                        'Joint against ordinary shifts with and without coding under matched resource limits.',
                secondary='Static equalities get zero shots and no alarm. Also evaluate all same-arm reruns. '
                          'Cluster by repair including all three calibrations. Reflection concerns ideal output.',
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/'release_factorial_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text())==json.loads(json.dumps(spec))
    else:
        lock.write_text(json.dumps(spec,indent=2))


def run(stage):
    check()
    small = stage=='smoke'
    repeats = 48 if small else 256
    if not small:
        freeze(repeats)
    tasks = [(device,*entry) for device in DEVICES for entry in panels(stage)]
    bank = {d:[] for d in DEVICES}
    start = perf_counter()
    workers = min(5,max(1,(os.cpu_count() or 4)//4))
    with ProcessPoolExecutor(workers) as pool:
        for i,group in enumerate(pool.map(prepare_cases,tasks),1):
            bank[group[0][0]['device']].extend(group)
            if i%7==0:
                print('compiled',i,len(tasks),round(perf_counter()-start,1),flush=True)
        results = list(pool.map(simulate,[(d,rows,repeats) for d,rows in bank.items()]))
    table = pd.concat([r[0] for r in results],ignore_index=True)
    usage = pd.concat([r[1] for r in results],ignore_index=True)
    assert len(table)==(73 if small else 433)*len(DEVICES)
    assert not table.duplicated(['device','program','value','controlled','basis']).any()
    report = pd.DataFrame(effects(table))
    for suffix,data in [('',table),('_usage',usage),('_effects',report)]:
        dest = OUT/f'release_factorial{suffix}_{stage}.csv'
        pending = dest.with_suffix('.partial')
        data.to_csv(pending,index=False)
        pending.replace(dest)
    print(table.groupby(['device','label','program'])[[*METHODS,'plain_holm','joint_shots']].mean().groupby(
            level=[0,1]).mean().round(5).to_string())
    print(usage.query('method=="joint"').groupby(['device','rerun'])[['any_false','miss','shot','shot_limit']].mean())
    print('Elapsed',round(perf_counter()-start,1))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
