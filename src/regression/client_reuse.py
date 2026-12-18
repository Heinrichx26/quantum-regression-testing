"""Reuse reference measurements across related calls within one repair and input suite."""
import sys
from collections import defaultdict
from pathlib import Path
from impact_study import corpus, downstream, freeze, CATALOG, STUDY, pd, np, seeds
from client_impact import phase_relation, kernel


def group_calls(matrices,projective):
    groups=[]
    for index,op in enumerate(matrices):
        for base,entries in groups:
            if projective:
                phase,residual=phase_relation(base,op)
                if phase is None:
                    continue
            else:
                phase=0.
                residual=np.linalg.norm(op-base,ord=2)
                if residual>1e-9:
                    continue
            entries.append((index,phase,residual))
            break
        else:
            groups.append((op,[(index,0.,0.)]))
    return groups


def compile_groups(matrices,cells):
    plans=[]
    for base,entries in group_calls(matrices,True):
        exact=group_calls([matrices[i] for i,_,_ in entries],False)
        if len(exact)<=2:
            for op,local in exact:
                plans.append((op,[(entries[k][0],0.,eps) for k,_,eps in local],False))
        else:
            plans.append((base,entries,True))
    return plans


def draws(table,n,repeats,rng):
    return np.stack([rng.multinomial(n,row/row.sum(),repeats) for row in table],axis=1)/n


def verify(matrices,precision,settings,rng_key):
    cells=2**precision
    targets=np.stack([downstream(m,precision)[0] for m in matrices])
    direct=[(op,entries,False) for op,entries in group_calls(matrices,False)]
    pooled=compile_groups(matrices,cells)
    suites=len(targets)
    inputs=targets.shape[1]
    total=suites*inputs*cells
    gap=np.diff(np.sort(targets,axis=-1)[...,-2:],axis=-1)[...,0]
    true=targets.argmax(-1)
    unique=(gap[::2]>1e-9)&(gap[1::2]>1e-9)
    shift=unique&(true[::2]!=true[1::2])
    for name,groups in [('cache',direct),('pooled',pooled),('same_cost',pooled)]:
        calls=sum(2 if move else 1 for _,_,move in groups)
        assert calls<=len(direct)
        for budget,repeats in settings:
            n=budget if name!='same_cost' else budget*len(direct)//calls
            constant=np.log(2*total/.05)/(2*n)
            estimates=np.zeros((suites,repeats,inputs,cells))
            radius=np.zeros((suites,1,1,cells))
            seen=[]
            for op,entries,move in groups:
                anchor=entries[0][0]
                main=targets[anchor]
                rng=seeds('paired_client',*rng_key,budget,anchor,n)
                histogram=draws(main,n,repeats,rng)
                if move:
                    offset=downstream(op*np.exp(-1j*np.pi/cells),precision)[0]
                    odd=draws(offset,n,repeats,rng)
                for i,angle,eps in entries:
                    seen.append(i)
                    error=eps*np.sqrt((cells-1)*(2*cells-1)/6)
                    if move:
                        weights=kernel(cells,angle)
                        u,v=weights[:,::2],weights[:,1::2]
                        estimates[i]=histogram@u.T+odd@v.T
                        span=np.ptp(u,axis=1)**2+np.ptp(v,axis=1)**2
                        prediction=main@u.T+offset@v.T
                    else:
                        estimates[i]=histogram
                        span=1.
                        prediction=main
                    radius[i]=np.sqrt(constant*span)+error
                    assert abs(prediction-targets[i]).max()<=error+1e-9
            assert sorted(seen)==list(range(suites))
            best=estimates.argmax(-1)
            lower=np.take_along_axis(estimates-radius,best[...,None],axis=-1)[...,0]
            second=np.where(np.arange(cells)==best[...,None],-np.inf,estimates+radius).max(-1)
            reliable=lower>second
            confident=reliable[::2]&reliable[1::2]
            wrong=(best!=true[:,None,:]) | (gap[:,None,:]<=1e-9)
            invalid=confident&(wrong[::2]|wrong[1::2])
            yield dict(method=name,budget=budget,repeats=repeats,inputs=inputs,versions=suites,
                    calls=calls*inputs,shots=calls*inputs*n,checks=unique.size*repeats,
                    unique=unique.sum()*repeats,flips=shift.sum()*repeats,
                    certified=confident.sum(),certified_flip=(confident&shift[:,None,:]).sum(),
                    errors=invalid.sum(),any_error=invalid.any(axis=(0,2)).sum(),
                    exposures=int((abs(estimates-targets[:,None])>radius).any(axis=(0,2,3)).sum()))


def run(stage):
    smoke=stage=='smoke'
    settings=[(512,16)] if smoke else [(512,256),(2048,256),(8192,256)]
    if not smoke:
        freeze('reuse',dict(precision=3,settings=settings,primary=2048,
          endpoint='Jointly certify the unique most probable outputs for both versions. '
                   'Simultaneous Hoeffding bound at .05 per repair over all states, parameters, bins and arms.',
          budget='Equal shots per circuit and a second comparison with the identical total cap. '
                 'Cache identical unitaries under both designs. Never share observations across repairs.'),
               [Path(__file__),CATALOG/'impact_replay_protocol.json',Path(__file__).with_name('client_impact.py')])
    jobs=defaultdict(list)
    for tag,package,fix,x,pair in corpus(False):
        if smoke and fix not in ('unroll','router','issue5308','matrix_phase'):
            continue
        jobs[tag,package,fix].extend(pair)
    log=pd.DataFrame(dict(panel=tag,package=package,fix=fix,**r) for (tag,package,fix),ops in jobs.items()
                     for r in verify(ops,3,settings,(tag,package,fix)))
    log.to_csv(STUDY/f'reuse_{stage}.csv',index=False)
    print(log.groupby(['budget','method'])[['calls','shots','checks','unique','certified','flips','certified_flip',
          'errors','any_error','exposures']].sum().to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
