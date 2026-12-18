"""Compute peak movement in turns using a common angular scale for every precision."""
from impact_study import corpus
from release_audit import read, write, effect, sys, np, pd


def distributions(matrix, cells):
    d = len(matrix)
    path = [np.column_stack((np.eye(d), np.ones(d)/np.sqrt(d)))]
    for _ in range(1,cells):
        path.append(matrix@path[-1])
    return (abs(np.fft.fft(path,axis=0)/cells)**2).sum(1).T


def run(stage):
    smoke = stage=='smoke'
    reference = read('impact',stage)
    records = []
    for tag,package,fix,x,pair in corpus(smoke):
        for precision in sorted(reference.precision.unique()):
            cells = 2**int(precision)
            left,right = [distributions(m,cells) for m in pair]
            a,b = left.argmax(1),right.argmax(1)
            gap = np.minimum(*[np.diff(np.sort(t,axis=1)[:,-2:]).ravel() for t in (left,right)])
            distance = abs(left-right).sum(1)/2
            steps = abs(a-b)
            turns = np.minimum(steps,cells-steps)/cells
            for i in range(len(a)):
                records.append(dict(panel=tag,package=package,fix=fix,value=x,precision=precision,state=i,
                         tv=distance[i],single=gap[i]>1e-9,turns=turns[i] if gap[i]>1e-9 else np.nan))
    raw = pd.DataFrame(records)
    both = raw.merge(reference,on=['panel','package','fix','value','precision','state'],validate='one_to_one')
    assert len(both)==len(reference)==len(raw) and (both.single==both.unique).all()
    assert ((both.turns>0)==both.mode_change).all()
    np.testing.assert_allclose(both.tv,both.distance,atol=1e-9,rtol=0)
    data = both[both.changed & both.equiv].copy()
    data['stratum'] = np.where(data.panel=='fresh_full','new_parameters','historical')
    keys = ['stratum','fix','value','state']
    matched = data[data.groupby(keys).single.transform('all')]
    rows = []
    for panel,part in matched.groupby('stratum'):
        for precision,group in part.groupby('precision'):
            for threshold in [1/32,1/16,1/8,1/4]:
                by_fix = (group.turns>=threshold).groupby(group.fix)
                stats = effect(panel,'shared','circular_displacement',by_fix.sum(),by_fix.size())
                rows.append(dict(**stats,precision=precision,threshold=threshold,inputs=len(group),
                              moved=(group.turns>=threshold).sum(),median_tv=group.tv.median()))
    results = pd.DataFrame(rows)
    write('caller_distance',stage,raw)
    write('angular_sensitivity',stage,results)
    print(results.query('threshold==0.125')[['panel','precision','inputs','moved','estimate','median_tv']].to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full') and __debug__
    run(sys.argv[1])
