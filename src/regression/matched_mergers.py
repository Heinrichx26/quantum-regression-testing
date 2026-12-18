"""Isolate phase reflection using five recent mergers on identical device-level tests."""
from guard_study import design, DEVICES
import numpy as np
from scipy.special import gammaincc
from scipy.stats import hypergeom
from calibrated_rules import statistics
from inputs import seeds
from controller_study import holm


def methods(p,rng):
    # Include the classical independent Fisher reference on the same inputs.
    yield 'fisher', -gammaincc(p.shape[1],-np.log(p).sum(1))
    yield from statistics(p,rng)


def null_bank(n,devices,split):
    rng = seeds('merger_null',n,devices,split)
    stats = {}
    for first in range(0,n,32768):
        p = rng.random((min(n-first,32768),devices))
        for name,values in methods(p,rng):
            stats.setdefault(name,[]).append(values)
    return {name:np.sort(np.concatenate(parts)) for name,parts in stats.items()}


def pvalues(values,reference,uniform):
    # Under the equality null, all ranks including that of the observation
    # are exchangeable. Randomized ties retain discrete conformal scores.
    lower = np.searchsorted(reference,values,'left')
    upper = np.searchsorted(reference,values,'right')
    return (len(reference)-upper+uniform*(upper-lower+1))/(len(reference)+1)


def validate(reference,cases):
    size = len(next(iter(reference.values())))
    held = null_bank(size,len(DEVICES),'check')
    rng = seeds('merger_validate',size)
    for name,values in held.items():
        p = pvalues(values,reference[name],rng.random(size))
        # Restore independence across comparisons after sorting the reference check.
        rng.shuffle(p)
        batches = p[:size//cases*cases].reshape(-1,cases)
        yield dict(method=name,n=size,nominal=.05,individual=(p<=.05).mean(),
                   families=len(batches),any_false=holm(batches).any(1).mean())


def exact_p(case,n,repeats,seed,rerun):
    rng = seeds(*seed)
    pair = case['pair']
    if rerun:
        pair = pair[[0,0]]
    region = case['signal'][0]>0
    q = np.clip(pair[:,region].sum(1),0,1)
    x,y = rng.binomial(n,q[:,None],size=(2,repeats))
    # A randomized right tail is uniform conditionally on the pooled margins.
    upper = hypergeom.sf(y,2*n,x+y,n)
    boundary = hypergeom.pmf(y,2*n,x+y,n)
    return np.clip(upper+rng.random(repeats)*boundary,1e-300,1.)


def evaluate(job):
    task,sizes,repeats = job
    device,package,fix,stage,_ = task
    entries = design(task)
    measurements = []
    for i,(meta,configs) in enumerate(entries):
        if not configs:
            measurements.append((meta,None))
            continue
        ordinary,symmetric = configs['plain'],configs['reflected']
        assert np.array_equal(ordinary['cost'],symmetric['cost'])
        assert np.array_equal(ordinary['cost'],ordinary['base'])
        rows = []
        for n in sizes:
            for rerun in (False,True):
                seed = ('fixed_mergers',device,package,fix,stage,n,i,rerun)
                rows.append(np.stack([exact_p(case,n,repeats,seed,rerun) for case in (ordinary,symmetric)]))
        measurements.append((meta,np.stack(rows)))
    return measurements


def paired_tests(pairs,lookup,scope):
    # Shape is 2 designs x active contexts x repeats x devices.
    _,k,repeats,devices = pairs.shape
    streams = []
    for pair in pairs:
        rng = seeds('matched_mergers',*scope,k,repeats)
        stream = {}
        for name,values in methods(pair.reshape(-1,devices),rng):
            p = pvalues(values,lookup[name],rng.random(len(values)))
            stream[name] = holm(p.reshape(k,repeats).T)
        streams.append(stream)
    for name in lookup:
        yield name,streams[0][name],streams[1][name]
