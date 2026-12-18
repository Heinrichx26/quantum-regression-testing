"""Two-stage testing of independent paired counts under a shared execution budget."""
import numpy as np
from scipy.special import ndtri, ndtr
from controller_study import holm
from joint_budget import projected_information, allocate
from paired_randomization import quantized, pair_gaps, tail


def stage_tail(counts, code, rng):
    gaps = pair_gaps(counts,code,rng)
    # Count the entire mass at the observed statistic in the upper tail.
    return tail(gaps,np.ones(len(gaps)))


def followup(initial, prices, limit, p):
    """Use only the first look to select the size of a fresh independent block."""
    early = holm(np.minimum(1.,5*p))
    remaining = limit - initial @ prices
    pending = ~early
    demand = (pending*initial) @ prices
    ratios = np.divide(remaining,demand,out=np.full(demand.shape,4.),where=demand>0)
    # A shared factor bounds the cost in every device and resource dimension.
    # Round to half-blocks to group equal-size sampling requests.
    multiple = np.minimum(8,np.floor(2*ratios.min(axis=1))).astype(int)
    counts = pending*(multiple[:,None]*initial//2)
    assert (counts@prices <= remaining).all() and (multiple>=2).all()
    return counts


def combine(first, second):
    """Bonferroni spending between an early test and an inverse-normal combination.

    Second-stage p-values are super-uniform conditional on the entire first
    stage under equal outputs. A skipped second test gets p=1. The two normal
    coefficients are fixed in advance, independently of the requested counts.
    """
    z = (ndtri(np.maximum(first,1e-15))+ndtri(np.maximum(second,1e-15)))/np.sqrt(2.)
    combined = np.minimum(5*first,1.25*ndtr(z))
    return holm(np.minimum(1.,combined))


def run_staged(signals, prices, sample, rng, repeats=1, n=64):
    """Run one suite or parallel repetitions with a count callback.

    sample(index, stage, rows, count) returns one pair of count matrices per
    device. Each row is a fresh draw of count observations from each arm.
    Prices have one column per physical resource and device for a matched shot.
    """
    prices = np.asarray(prices,dtype=float)
    if not signals or repeats<1 or n<8 or prices.ndim!=2 or len(prices)!=len(signals):
        raise ValueError('Expected nonempty aligned suites and positive budgets')
    if not np.isfinite(prices).all() or (prices<0).any() or (prices.sum(1)==0).any():
        raise ValueError('Invalid execution costs')
    codes = [quantized(s) for s in signals]
    information = np.array([projected_information(s,c) for s,c in zip(signals,codes,strict=True)])
    budget = n*prices.sum(0)
    planned = allocate(information,prices,n)
    initial = planned//2
    rows = np.arange(repeats)

    def test(i,stage,selected,count):
        counts = list(sample(i,stage,selected,count))
        if len(counts)!=len(codes[i]):
            raise ValueError('Missing device counts')
        for pair,code in zip(counts,codes[i],strict=True):
            if len(pair)!=2:
                raise ValueError('Missing arm')
            for arm in pair:
                if (arm.shape!=(len(selected),len(code)) or not np.issubdtype(arm.dtype,np.integer)
                        or (arm<0).any() or not (arm.sum(1)==count).all()):
                    raise ValueError('Invalid shot counts')
        return stage_tail(counts,codes[i],rng)

    first = np.column_stack([test(i,0,rows,count) for i,count in enumerate(initial)])
    extra = followup(initial,prices,budget,first)
    second = np.ones_like(first)
    for i,column in enumerate(extra.T):
        for count in np.unique(column[column>0]):
            selected = np.flatnonzero(column==count)
            second[selected,i] = test(i,1,selected,count)
    return combine(first,second), initial, extra, first, second
