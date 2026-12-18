"""Constrained probe selection and disjoint sequential sampling of archived IBM counts."""
from release_catalog import STUDY, freeze, WORKERS, ProcessPoolExecutor, Path, pd, np
from release_budget import evaluate
from discrete_power import allocate, single_look
from hardware_replay import DIGESTS, TOTAL, SOURCE, load, seeds
from scipy.optimize import milp, Bounds, LinearConstraint
import sys


def plan(offset,method):
    """Optimize matched pairs on the recorded angle grid before opening the counts."""
    starts=np.arange(offset,36,6)
    grid=np.deg2rad(5*np.arange(37))
    predicted=.5+.45*np.cos(grid)
    options=[]
    for j,i in enumerate(starts):
        room=min(i,35-i)
        if method=='direct':
            room=0
        if method=='local':
            room=min(room,2)
        for extend in range(room+1):
            a,b=i-extend,i+1+extend
            scale=np.sin(np.pi/72)/np.sin((grid[b]-grid[a])/2)
            for func in [np.sin,np.cos]:
                assert abs(func(grid[i+1])-func(grid[i])-scale*(func(grid[b])-func(grid[a])))<1e-12
            low,high=predicted[a],predicted[b]
            center=(low+high)/2
            slope=high-low
            signal=np.array([[-slope,slope],[1-center,center]])
            value=np.log(slope**2/(center*(1-center)))
            options.append((j,i,a,b,scale,signal,value))
    matrix=np.zeros((43,len(options)))
    for col,(j,_,a,b,*_) in enumerate(options):
        matrix[[j,6+a,6+b],col]=1
    constraints=LinearConstraint(matrix,np.r_[np.ones(6),np.zeros(37)],np.ones(43))
    fit=milp(-np.array([v[-1] for v in options]),integrality=1,bounds=Bounds(0,1),constraints=constraints,
             options={'mip_rel_gap':0.})
    assert fit.success
    selected=[options[i] for i in np.flatnonzero(fit.x>.5)]
    assert len(selected)==6 and len({k for v in selected for k in v[2:4]})==12
    return selected


def trial(job):
    device,offset,n,repeats,mode,settings=job
    counts=load(device)
    key=('grid_replay',device,offset,n,mode)
    mask=seeds(*key,'mask').random((repeats,6))<{'null':1.,'mixed':.25,'all':0.}[mode]
    logs=[]
    for method,probes in settings.items():
        for policy in ('fixed','adaptive','fisher','discrete'):
            remaining=np.broadcast_to(counts,(repeats,len(counts))).copy()
            total=np.full_like(remaining,TOTAL)
            def sample(i,stage,selected,count):
                _,_,a,b,_,_,_=probes[i]
                rng=seeds(*key,i,a,b,stage,count)
                def draw(wire):
                    slot=(selected,wire)
                    successes=remaining[slot]
                    observed=rng.hypergeometric(successes,total[slot]-successes,count)
                    remaining[slot]-=observed
                    total[slot]-=count
                    return np.column_stack([count-observed,observed])
                return draw(a),draw(np.where(mask[selected,i],a,b))
            if policy in ('fisher','discrete'):
                sizes=allocate(probes,n) if policy=='discrete' else [n]*6
                flags,spent,extra=single_look(sizes,sample,repeats)
            else:
                flags,spent,extra=evaluate([[i] for i in range(6)],[v[5] for v in probes],np.full((6,1),2),
                                sample,seeds(*key,'perm'),policy,repeats,n)
            assert (spent.sum(1)<=n*6).all()
            assert (total>=remaining).all() and (remaining>=0).all()
            np.testing.assert_array_equal((TOTAL-total).sum(1),2*spent.sum(1))
            hits=flags & ~mask
            false=flags & mask
            logs.append(pd.DataFrame(dict(device=device,offset=offset,n=n,method=method,policy=policy,mode=mode,
                        trial=np.arange(repeats),changes=(~mask).sum(1),hits=hits.sum(1),false=false.sum(1),
                        any_false=false.any(1),shots=2*spent.sum(1),retests=extra)))
    return pd.concat(logs,ignore_index=True)


def run(stage):
    smoke=stage=='smoke'
    offsets=[0,3] if smoke else range(6)
    sizes=[64] if smoke else [32,64,128]
    repeats=32 if smoke else 256
    methods=['direct','local','joint']
    settings={offset:{m:plan(offset,m) for m in methods} for offset in offsets}
    if not smoke:
        freeze('grid',dict(source=SOURCE,sha256_counts=DIGESTS,primary=64,methods=methods,sizes=sizes,
               repeats=repeats,task='all 36 adjacent 5 degree contrasts, six disjoint pairs per suite. '
               'Without replacement across arms, stages and comparisons inside each replay. '
               'Replays share the archived populations. Mixed means 25 percent masked same-setting tests.'),
               [Path(__file__),Path(__file__).with_name('discrete_power.py'),
                Path(__file__).with_name('hardware_replay.py'),Path(__file__).with_name('release_budget.py')])
    tasks=[(d,j,n,repeats,mode,settings[j]) for d in DIGESTS for j in offsets for n in sizes
           for mode in ['all','mixed','null']]
    with ProcessPoolExecutor(min(WORKERS,4)) as pool:
        records=pd.concat(pool.map(trial,tasks),ignore_index=True)
    plans=pd.DataFrame([dict(offset=j,method=m,start=i,low=a,high=b,scale=c)
               for j,bank in settings.items() for m,probes in bank.items() for _,i,a,b,c,_,_ in probes])
    summary=records.groupby(['device','n','mode','method','policy']).agg(
        hits=('hits','sum'),changes=('changes','sum'),family_error=('any_false','mean'),shots=('shots','mean'))
    summary['recall']=summary.hits/summary.changes.replace(0,np.nan)
    records.to_csv(STUDY/f'ibm_runs_{stage}.csv.gz',index=False)
    plans.to_csv(STUDY/f'ibm_plans_{stage}.csv',index=False)
    summary.to_csv(STUDY/f'ibm_summary_{stage}.csv')
    print(summary.query('n==64 and mode=="mixed"').round(4).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
