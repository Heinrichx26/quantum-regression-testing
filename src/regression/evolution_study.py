"""Benchmark a genuine scalar compiler regression inside wider phase-estimation clients."""
from release_catalog import CATALOG, STUDY, freeze, write_json, ProcessPoolExecutor, Path, pd, np, sys, json
from phase_measurement import (histograms, weights, estimate, simulate_decoder, rotated,
                               AerSimulator, QuantumCircuit, Operator)
from inputs import seeds
from phase_design import design
from downstream_qpe import downstream
from time import perf_counter
import subprocess


def exports(jobs):
    records=[]
    for version in ['1.3.1','current']:
        call=subprocess.run([sys.executable,str(Path(__file__).with_name('wide_evolution.py')),version],
                            input=json.dumps(jobs),capture_output=True,text=True)
        if call.returncode:
            raise ValueError(call.stderr)
        rows=json.loads(call.stdout)
        assert all(r['sdk']==('2.4.2' if version=='current' else version) for r in rows)
        records.append(rows)
    for (family,width,c),old,new in zip(jobs,*records,strict=True):
        assert old['gates']==new['gates'] and old['width']==new['width']==width
        assert abs(np.exp(1j*old['phase'])-np.exp(-.25j*c))<1e-10
        assert abs(np.exp(1j*new['phase'])-np.exp(-.125j*c))<1e-10
    return records


def evaluation_register(record,initial):
    # The benchmark oracle alone simulates the work register. Test planning uses gates and phases.
    width=record['width']
    step=QuantumCircuit(width)
    for gate,wires,params in record['gates']:
        getattr(step,gate)(*params,*wires)
    path=QuantumCircuit(width)
    if initial=='alternating':
        path.x(list(range(0,width,2)))
    for power in range(8):
        if power:
            path.compose(step,inplace=True)
        path.save_statevector(label=str(power))
    backend=AerSimulator(method='statevector',max_parallel_threads=1)
    states=backend.run(path,shots=1,seed_simulator=19764).result().data(0)
    vectors=np.stack([np.asarray(states[str(i)]) for i in range(8)])
    rho=(vectors@vectors.conj().T)/8
    assert abs(np.trace(rho)-1)<1e-9
    if width<=4 and initial=='zero':
        exact=downstream(Operator(step).data,3)[0][0]
        np.testing.assert_allclose(histograms(rho,[0],'ideal',False)[0],exact,atol=1e-9,rtol=0)
    return rho


def study(task):
    old,new,initial,devices,settings=task
    name,width=old[0]['family'],old[0]['width']
    assert all(r['gates']==new[0]['gates'] for r in old+new)
    angles=np.array([r['phase'] for row in zip(new,old,strict=True) for r in row])
    distinct,index=np.unique(angles,return_inverse=True)
    start=perf_counter()
    rho=evaluation_register(old[0],initial)
    seconds=perf_counter()-start
    outcomes=[]
    ideal=histograms(rho,angles,'ideal',False)
    for device in devices:
        if device!='ideal':
            check=simulate_decoder(device,rotated(rho,angles[:3]))
            np.testing.assert_allclose(check,histograms(rho,angles[:3],device,False),atol=1e-9,rtol=0)
        for cycle in [False,True]:
            target=histograms(rho,angles,device,cycle)
            modes=target.argmax(1)
            unique=np.diff(np.sort(target,axis=1)[:,-2:]).ravel()>1e-9
            comparable=unique[::2]&unique[1::2]
            changes=(modes[::2]!=modes[1::2])&comparable
            for method in ['direct','fourier','two','bounded']:
                if method=='direct':
                    points=distinct
                    coeff=weights(points,method)[index]
                elif method=='fourier':
                    points=2*np.pi*np.arange(15)/15
                    coeff=weights(angles,method)
                elif method=='two':
                    points=[0,-np.pi/8]
                    coeff=weights(angles,method)
                for cap,repeats in settings:
                    bound=np.zeros(len(angles))
                    if method=='bounded':
                        points,coeff,bound=design(tuple(angles),cap)
                    distributions=histograms(rho,points,device,cycle)
                    estimate_mean=np.einsum('sk,tsjk->tj',distributions,coeff)
                    bias=abs(estimate_mean-target).sum(1)/2
                    supported=cycle or method!='two' or device=='ideal'
                    if supported:
                        assert (bias<=bound+1e-9).all()
                    n=cap//len(points)
                    samples,best,valid=estimate(distributions,coeff,n,repeats,
                         seeds('release_wide',name,width,initial,device,cycle,method,cap),bound)
                    confident=valid[:,::2]&valid[:,1::2]
                    wrong=(best!=modes)|~unique
                    invalid=confident&(wrong[:,::2]|wrong[:,1::2])
                    outcomes.append(dict(family=name,width=width,initial=initial,device=device,cycle=cycle,
                        method=method,cap=cap,shots=n*len(points),settings=len(points)*(8 if cycle else 1),
                        supported=supported,max_bound=bound.max(),unique_phases=len(distinct),
                        repeats=repeats,checks=len(changes)*repeats,
                        unique=comparable.sum()*repeats,flips=changes.sum()*repeats,
                        certified=confident.sum(),certified_flip=(confident&changes).sum(),
                        errors=invalid.sum(),family_error=invalid.any(1).sum(),bias=bias.mean(),max_bias=bias.max(),
                        mean_l1=abs(samples-target).sum(2).mean(),oracle_seconds=seconds,
                        ideal_tv=abs(target-ideal).sum(1).mean()/2,gates=len(old[0]['gates'])))
    return outcomes


def run(stage):
    smoke=stage=='smoke'
    families=['ising','heisenberg','dimer']
    widths=[4] if smoke else [8,12,16,20]
    levels=([0.,.3,1.,1.5,2.5] if smoke else [0.,*np.linspace(.07,3.4,24)])
    devices=['ideal','lagos'] if smoke else ['ideal','jakarta','lagos','nairobi']
    settings=[(3840,16)] if smoke else [(7680,128),(30720,128)]
    initials=['zero','alternating']
    if not smoke:
        freeze('wide_client',dict(versions=['1.3.1','2.4.2'],families=families,widths=widths,levels=levels,
            settings=settings,initials=initials,devices=devices,primary=7680,
            native='Select phase offsets using the mean simultaneous bound on native measurement events.',
            target='Matched distributions within native or cyclic acquisition. Noise on the decoding '
                   'and measurement operations only. One underlying identity-term repair. '
                   'The two-grid native noisy estimate is a misspecification check.'),
            [Path(__file__),Path(__file__).with_name('wide_evolution.py'),
             Path(__file__).with_name('phase_measurement.py'),Path(__file__).with_name('client_impact.py'),
             Path(__file__).with_name('phase_design.py'),Path(__file__).with_name('simulate.py')])
    jobs=[(family,width,c) for width in widths for family in families for c in levels]
    old,new=exports(jobs)
    write_json(CATALOG/f'evolution_{stage}.json',[old,new])
    k=len(levels)
    tasks=[(old[i:i+k],new[i:i+k],state,devices,settings) for i in range(0,len(old),k) for state in initials]
    with ProcessPoolExecutor(3) as pool:
        table=pd.DataFrame(row for batch in pool.map(study,tasks) for row in batch)
    table.to_csv(STUDY/f'evolution_{stage}.csv',index=False)
    print(table[table.cap==settings[0][0]].groupby(['device','cycle','method'])[
          ['bias','mean_l1','checks','certified','errors']].mean().round(6).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
