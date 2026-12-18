"""Conditional evidence with an arm-blind estimate of the sampling variance."""
from functools import lru_cache
import numpy as np
from scipy.special import gammaln, i0e
from batch_evidence import LOOKS, next_block


SCALES = np.array([1., .6, 1.6, .25, 2.5])
MASS = np.array([.5, .2, .15, .1, .05])


@lru_cache(None)
def log_balance(n):
    return gammaln(2*n+1) - 2*gammaln(n+1) - 2*n*np.log(2.)


def update(left, right, signal, history):
    """Condition on block totals. History contains previous pooled counts only."""
    a, b = np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)
    if a.ndim != 2 or b.shape != a.shape or history.shape != a.shape or not len(a):
        raise ValueError('Matched histories and two arms required')
    n = int(a[0].sum())
    if n <= 0 or (a < 0).any() or (b < 0).any() or not (a.sum(1) == n).all() or not (b.sum(1) == n).all():
        raise ValueError('Invalid arm sizes')
    pooled = a + b
    slope, center = signal
    mass = history + pooled + 256*center
    density = mass / mass.sum(axis=1, keepdims=True)
    direction = slope / (2*density + .06/a.shape[1])
    direction -= (pooled*direction).sum(axis=1, keepdims=True)/(2*n)
    # Independent tilted labels with probabilities (1 +/- z)/2. Under the null,
    # conditioning on balance contributes Pr_0(balance)/Pr_z(balance).
    # The integral bound on Pr_z(balance) holds for any pooled-data tilt.
    z = np.clip(direction[:,:,None] * SCALES, -.94, .94)
    variance = .25*(2*n - np.einsum('bi,bij,bij->bj', pooled, z, z))
    odds = np.einsum('bi,bij->bj', a, np.log1p(-z)) + np.einsum('bi,bij->bj', b, np.log1p(z))
    return odds + log_balance(n) - np.log(i0e(variance)) - 1e-8


def paths(pair, signal, cases, repeats, rng, extend):
    """Potential outcomes. Record success and a separate futility stop after screening."""
    first = np.zeros(repeats, dtype=int)
    last = np.zeros_like(first)
    pooled = np.zeros((repeats, len(signal[0])), dtype=np.int64)
    wealth = np.zeros((repeats, len(MASS)))
    active = np.arange(repeats)
    previous = 0
    for size in LOOKS:
        if not len(active) or (not extend and size > 1024):
            break
        counts = [rng.multinomial(size-previous, p, len(active)) for p in pair]
        wealth[active] += update(*counts, signal, pooled[active])
        pooled[active] += counts[0] + counts[1]
        alarm = np.exp(np.minimum(wealth[active], 50.)) @ MASS >= cases/.05
        first[active[alarm]] = size
        # A negative likelihood trend under the attenuated model releases the
        # remaining budget. This rule cannot create a rejection.
        stop = alarm | ((size >= 1024) & (wealth[active,1] <= -4.))
        last[active[stop]] = size
        active = active[~stop]
        previous = size
    return first, last


def share(first, last, eligible, costs):
    """Stop on hits or futility. Only observations up to the current look are used."""
    allowance = np.where(eligible, 1024, 64)
    limit = costs.sum(axis=0) * 1024
    used = np.where((last > 0) & (last <= allowance), last, allowance)
    fixed = (first > 0) & (first <= 1024)
    active = eligible & ((last == 0) | (last > 1024))
    previous = 1024
    for size in LOOKS[LOOKS.index(previous)+1:]:
        step = size - previous
        available = next_block(active, costs, limit-used@costs, step)
        advance = active & (available[:,None] >= step)
        if not advance.any():
            break
        used += advance*step
        active = advance & ((last == 0) | (last > used))
        previous = size
    assert np.all(used@costs <= limit)
    return fixed, (first > 0) & (first <= used), used
