"""Recheck weak measurement evidence from the program without hardware outcomes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from transfer_cases import candidates, FOLDER, OUT, pd, np, sha256, ideal, plan
from tangent_score import predict
from patch_bound import certify, truncation_bound, parity_derivative
from multi_edit import PathProbe
from math import factorial
from itertools import combinations


def difference_bound(left,right):
    """Return a witness for ideal terminal-output distance or zero if unresolved."""
    path = plan(left,right)
    if path is None:
        return None
    direction = predict(path)
    if direction is None:
        return None
    estimate = certify(path,direction)
    estimate['nodes'] = 1 if estimate['midpoint'] else 2
    if estimate['lower']:
        return estimate
    # Higher-order Gauss integration when two derivative samples are inconclusive.
    # For the normalized integral over [-1,1], the constant is the squared
    # norm of the monic Legendre polynomial divided by (2m)!.
    delta = path.stop-path.start
    bandwidth = abs(delta).sum()/2
    _, output = direction
    nodes = 4
    grid,weights = np.polynomial.legendre.leggauss(nodes)
    states = []
    for x in grid:
        shift = delta*x/2
        local = PathProbe(path.template,path.start+shift,path.stop+shift)
        state,_ = predict(local)
        states.append(state)
    loss = sum(w*truncation_bound(path,s) for w,s in zip(weights,states))/2
    factor = 2**(2*nodes)*factorial(nodes)**4/((2*nodes+1)*factorial(2*nodes)**3)
    remainder = factor*bandwidth**(2*nodes+1)
    best, location = 0., ()
    for order in [1,2]:
        for support in combinations(output,order):
            slope = abs(sum(w*parity_derivative(s,support) for w,s in zip(weights,states)))/2
            if slope>best:
                best,location = slope,support
    linear = np.linalg.norm(delta)*best/2
    estimate.update(lower=max(0.,linear-loss-remainder-1e-9),linear=linear,truncation=loss,
                    remainder=remainder,nodes=nodes,support=','.join(str(output[q]) for q in location))
    return estimate


def evaluate(job):
    family,width,draw = job
    rows = []
    for edit,left,right in candidates(job):
        start = perf_counter()
        result = difference_bound(left,right)
        seconds = perf_counter()-start
        # The endpoint oracle is restricted to evaluation, after the bound is fixed.
        gap = ideal(right)-ideal(left)
        distance = abs(gap).sum()/2
        support = [int(i) for i in result['support'].split(',') if i]
        event = sum(((np.arange(len(gap))>>q)&1) for q in support)%2==1
        exact = abs(gap[event].sum()) if support else 0.
        assert result['lower']<=exact+1e-10 and exact<=distance+1e-10
        rows.append(dict(program='_'.join(map(str,job)),family=family,width=width,draw=draw,edit=edit,
                         distance=distance,exact_event=exact,seconds=seconds,**result))
    return rows


def run(stage):
    smoke = stage=='smoke'
    source = OUT/f'factorial_{stage}.csv'
    plans = OUT/f'factorial_plan_{stage}.csv'
    comparisons = pd.read_csv(source).query('mode=="original"')
    meta = pd.read_csv(plans)
    jobs = list(meta[['family','width','draw']].drop_duplicates().itertuples(index=False,name=None))
    if not smoke:
        files = [Path(__file__),FOLDER/'factorial_protocol.json',source,plans]
        spec = dict(target='Retrospective lower bounds for ideal program semantics. One, two or four nodes. '
                    'Compare with observed parity event and total variation on every endpoint pair.',
                    sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
        lock = FOLDER/'semantic_protocol.json'
        if lock.exists():
            assert json.loads(lock.read_text())==spec
        else:
            lock.write_text(json.dumps(spec,indent=2))
    with ProcessPoolExecutor(min(5,max(1,(os.cpu_count() or 4)//4))) as pool:
        data = pd.DataFrame(r for items in pool.map(evaluate,jobs) for r in items)
    keys = ['program','edit']
    rates = comparisons.pivot(index=keys,columns='scope',values='joint')
    data = data.merge(rates,on=keys,how='left',validate='one_to_one')
    data = data.merge(meta[keys+['ideal_tv','label']],on=keys,how='left',validate='one_to_one')
    assert data.label.isna().equals(data.edit=='cancellation')
    data['label'] = data.label.fillna('same_output')
    assert ((data.label=='changed')==(data.distance>1e-8)).all()
    assert (data.loc[data.label=='same_output','lower']==0).all()
    np.testing.assert_allclose(data.distance,data.ideal_tv.fillna(0),atol=1e-9,rtol=0)
    data.to_csv(OUT/f'semantic_{stage}.csv',index=False)
    print(data.groupby(['label','nodes']).agg(total=('lower','size'),positive=('lower',lambda x:(x>0).sum()),
                                              seconds=('seconds','mean')))
    print(data.query('label=="changed"').nsmallest(6,'suite')[['program','edit','distance','lower','exact_event','suite']].to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
