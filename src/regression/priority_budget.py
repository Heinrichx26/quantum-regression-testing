"""Choose affordable blocks from accumulated evidence under four resource limits."""
import numpy as np
from suite_controller import SequentialTest, looks, MASS
from factorial_study import allocate
from readout_network import strength


def wealth(test):
    return np.exp(np.minimum(test.log_wealth, 50.)) @ MASS


def admit(active, remaining, prices, score, policy='priority'):
    """Rank only when the complete next round is unaffordable.

    Each row represents one independent batch. Score is the current mixture
    evidence divided by its rejection threshold, before the next block.
    """
    if policy not in ('sync', 'cost', 'priority'):
        raise ValueError('Unknown admission policy')
    accepted = active.copy()
    short = (active @ prices > remaining).any(axis=1)
    accepted[short] = False
    if policy == 'sync' or not short.any():
        return accepted
    rows = np.flatnonzero(short)
    funds = remaining[rows].copy()
    burden = np.max(prices[None,:,:]/np.maximum(funds[:,None,:], 1), axis=2)
    priority = 1/burden if policy == 'cost' else score[rows]/burden
    order = np.argsort(-np.where(active[rows], priority, -1.), axis=1, kind='stable')
    for indices in order[:,:active[rows].sum(axis=1).max()].T:
        price = prices[indices]
        take = active[rows,indices] & (price <= funds).all(axis=1)
        accepted[rows[take],indices[take]] = True
        funds[take] -= price[take]
    return accepted


def run_prioritized(cases, sample, rng, cap=1024, charge=8, policy='priority'):
    """Execute compiled comparisons with the regression_batch sampler contract."""
    if not cases:
        return {}
    if not isinstance(cap,int) or not 0 < cap <= 1024 or not isinstance(charge,int) or charge < 0:
        raise ValueError('Expected a positive per-arm cap up to 1024 and a nonnegative setup price')
    keys = list(cases)
    pairs = list(cases.values())
    costs = np.stack([case.cost for case in pairs])
    settings = np.array([len(case.weights) for case in pairs])
    funds = cap*sum(case.base_cost for case in pairs) - charge*(settings @ costs)
    sizes = looks(len(keys))
    if (funds < sizes[0]*costs.sum(axis=0)).any():
        raise ValueError('Insufficient budget for initial coverage')
    cut, extend = allocate(np.array([c.information for c in pairs]),
                           np.array([strength(c.signal) for c in pairs]), True)
    tests = [SequentialTest(c.signal, t) for c,t in zip(pairs,cut,strict=True)]
    score = 1/cut
    active = np.ones(len(keys), dtype=bool)
    last = 0
    for size in sizes:
        step = size-last
        active = admit(active[None,:], funds[None,:], step*costs, score[None,:], policy)[0]
        if not active.any():
            break
        funds -= step*(active @ costs)
        for i in np.flatnonzero(active):
            case = pairs[i]
            hist = np.zeros((2, 2**case.circuit.num_clbits), dtype=np.int64)
            for arm,circuit,n in case.settings(step,rng):
                counts = np.asarray(sample(keys[i],arm,circuit,n))
                if (counts.shape != hist[arm].shape or not np.issubdtype(counts.dtype,np.integer)
                        or (counts < 0).any() or counts.max() > n or int(counts.sum()) != n):
                    raise ValueError('Sampler returned invalid counts')
                hist[arm] += counts.astype(np.int64)
            _, stop = tests[i].observe(*hist)
            score[i] = wealth(tests[i])[0]/cut[i]
            active[i] = extend[i] and not stop[0]
        last = size
    return {key:dict(alarm=bool(tests[i].hit[0]), shots=2*tests[i].size, alpha=1/cut[i],
                     resources=2*tests[i].size*costs[i], setup=2*charge*settings[i]*costs[i])
            for i,key in enumerate(keys)}
