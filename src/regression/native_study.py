"""Test virtual phase binding under decoder-only noise and full circuit noise."""
from evolution_study import (exports, evaluation_register, design, weights, estimate, seeds, histograms,
                             CATALOG, STUDY, freeze, write_json, Path, sys, np, pd, ProcessPoolExecutor)
from native_client import reference_state, compile_circuit, probabilities
from placement_study import TRANSFER, simulate


def plans(angles, cap):
    unique, index = np.unique(angles,return_inverse=True)
    zero = np.zeros(len(angles))
    yield 'direct', unique, weights(unique,'direct')[index], zero
    yield 'fourier', 2*np.pi*np.arange(15)/15, weights(angles,'fourier'), zero
    yield 'bounded', *design(tuple(angles),cap)


def compare(baseline, target, plans_at_cap, distributions, cap, repeats, key):
    true = target.argmax(1)
    unique = np.diff(np.sort(target,axis=1)[:,-2:]).ravel()>1e-9
    eligible = unique[::2] & unique[1::2]
    flips = (true[::2]!=true[1::2]) & eligible
    ideal = baseline.argmax(1)
    agree = (true==ideal)
    for method, points, coeff, bound in plans_at_cap:
        data = np.array([distributions[x] for x in points])
        bias = abs(np.einsum('sk,tsjk->tj',data,coeff)-target).sum(1)/2
        assert (bias<=bound+1e-9).all()
        n = cap//len(points)
        rng = seeds('native_client',*key,method,cap)
        samples,best,valid = estimate(data,coeff,n,repeats,rng,bound)
        both = valid[:,::2] & valid[:,1::2]
        wrong = (best!=true)|~unique
        error = both & (wrong[:,::2]|wrong[:,1::2])
        yield dict(method=method,cap=cap,shots=n*len(points),settings=len(points),repeats=repeats,
                   checks=len(eligible)*repeats,unique=eligible.sum()*repeats,flips=flips.sum()*repeats,
                   certified=both.sum(),certified_flip=(both&flips).sum(),errors=error.sum(),
                   ideal_match=(both&agree[::2]&agree[1::2]).sum(),family_error=error.any(1).sum(),
                   max_bias=bias.max(),max_bound=bound.max(),mean_l1=abs(samples-target).sum(2).mean(),
                   ideal_tv=abs(target-baseline).sum(1).mean()/2)


def task(job):
    old,new,initial,devices,settings = job
    simulate.DEVICES.update(TRANSFER)
    record = old[0]
    assert all(row['gates']==record['gates'] for row in old+new)
    family,width = record['family'],record['width']
    complete = width<=3
    rho = reference_state(record,initial) if complete else evaluation_register(record,initial)
    circuit = compile_circuit(record if complete else None,initial)
    angles = np.array([op['phase'] for pair in zip(new,old,strict=True) for op in pair])
    baseline = histograms(rho,angles,'ideal',False)
    designs = {cap:list(plans(angles,cap)) for cap,_ in settings}
    query = np.unique(np.concatenate([p for values in designs.values() for _,p,_,_ in values]))
    checks = histograms(rho,query[[0,len(query)//2,-1]],'ideal',False)
    rows = []
    for device in devices:
        native, noiseless, mapping = probabilities(circuit,device,query,None if complete else rho)
        np.testing.assert_allclose(checks,noiseless,atol=1e-8,rtol=0)
        bank = dict(zip(query,native,strict=True))
        truth = np.array([bank[a] for a in angles])
        key = family,width,initial,device
        for cap,repeats in settings:
            rows.extend(dict(family=family,width=width,initial=initial,device=device,
                             noise='complete' if complete else 'decoder',order='-'.join(map(str,mapping)),
                             cx=circuit.count_ops()['cx'],**r)
                        for r in compare(baseline,truth,designs[cap],bank,cap,repeats,key))
    return rows


def run(stage):
    smoke = stage=='smoke'
    families = ['ising','heisenberg','dimer']
    widths = [2,3,8] if smoke else [2,3,8,12,16,20]
    devices = ['lagos','nairobi'] if smoke else ['jakarta','lagos','nairobi','oslo','perth']
    levels = [0.,*np.linspace(.07,3.4,24)]
    settings = [(7680,16)] if smoke else [(7680,128),(30720,128)]
    initials = ['zero'] if smoke else ['zero','alternating']
    if not smoke:
        freeze('native_client',dict(families=families,widths=widths,levels=levels,devices=devices,
               initials=initials,settings=settings,primary=7680,
               outcome='Both most likely outputs of the compiled noisy client per input, all fixed phases. '
               'Full gate noise for width 2 and 3. Decoder and readout only for the larger registers.'),
               [Path(__file__),Path(__file__).with_name('native_client.py'),CATALOG/'wide_client_protocol.json'])
    jobs = [(family,w,c) for w in widths for family in families for c in levels]
    old,new = exports(jobs)
    write_json(CATALOG/f'native_{stage}.json',[old,new])
    step = len(levels)
    tasks = [(old[i:i+step],new[i:i+step],initial,devices,settings)
             for i in range(0,len(old),step) for initial in initials]
    with ProcessPoolExecutor(4) as pool:
        report = pd.DataFrame(r for group in pool.map(task,tasks) for r in group)
    report.to_csv(STUDY/f'native_{stage}.csv',index=False)
    print(report.query('cap==7680').groupby(['noise','device','method'])[
        ['checks','certified','flips','certified_flip','errors','ideal_match','mean_l1']].mean().round(4).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
