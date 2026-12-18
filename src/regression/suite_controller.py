"""Allocate simultaneous error and measurement budgets before and during a suite."""
import numpy as np
from pooled_evidence import MASS, LOOKS, update, next_block
from pooled_study import forecast
from simulate import split


def calibrated_forecast(mapped, path, scale, target):
    """Transform nominal readout to per-wire symmetric public calibration rates."""
    slope, center = forecast(mapped,path,scale)
    _, wires = split(mapped)
    values = np.stack([slope,center]).reshape((2,)+(2,)*len(wires))
    for i, wire in enumerate(wires):
        rate = target['measure'][wire,].error
        # Undo the nominal 2.5% binary symmetric channel before applying the new one.
        flip = (rate-.025)/.95
        values = (1-flip)*values+flip*np.flip(values,axis=len(wires)-i)
    return values.reshape(2,-1)


def thresholds(info, alpha=.05, cap=1024):
    """Spend a uniform half of alpha and distribute the rest by predicted cost."""
    info = np.asarray(info, dtype=float)
    if (not info.size or info.ndim != 1 or not (0 < alpha < 1) or cap <= 0
            or (info < 0).any() or not np.isfinite(info).all()):
        raise ValueError('Invalid family or level')
    # A comparison with < 1 expected unit even at the whole suite ceiling
    # retains a screening test. All priorities are fixed before observations.
    resolved = info*cap*len(info) >= 1
    need = np.zeros_like(info)
    np.divide(1., info, out=need, where=resolved)
    if not resolved.any():
        need.fill(1.)
    weight = .5/len(info) + .5*need/need.sum()
    return 1/(alpha*weight), resolved


def looks(n):
    sizes = [s for s in LOOKS if s <= 1024]
    sizes.extend(range(1152,min(8192,1024*n)+1,128))
    sizes.extend(range(9216,min(LOOKS[-1],1024*n)+1,1024))
    sizes.extend(range(LOOKS[-1]+8192, 1024*n+1, 8192))
    return tuple(sizes)


class SequentialTest:
    """Update live evidence for parallel independent repeats of one comparison."""
    def __init__(self, signal, threshold, repeats=1):
        self.signal = signal
        self.threshold = float(threshold)
        self.counts = np.zeros((repeats,len(signal[0])), dtype=np.int64)
        self.log_wealth = np.zeros((repeats,len(MASS)))
        self.active = np.arange(repeats)
        self.stop = np.zeros(repeats, dtype=int)
        self.hit = np.zeros(repeats, dtype=int)
        self.size = 0

    def observe(self, left, right):
        a,b = np.atleast_2d(left),np.atleast_2d(right)
        if len(a) != len(self.active) or any(not np.issubdtype(v.dtype,np.integer) for v in (a,b)):
            raise ValueError('Expected integer counts for open comparisons')
        ix = self.active
        odds = update(a,b,self.signal,self.counts[ix])
        self.size += int(a[0].sum())
        self.counts[ix] += a.astype(np.int64)+b.astype(np.int64)
        self.log_wealth[ix] += odds
        hit = np.exp(np.minimum(self.log_wealth[ix],50.)) @ MASS >= self.threshold
        self.hit[ix[hit]] = self.size
        stop = hit | ((self.size>=1024) & (self.log_wealth[ix,1]<=-5.))
        self.stop[ix[stop]] = self.size
        self.active = ix[~stop]
        return hit, stop


def spend(hit, stop, resolved, costs, sizes):
    """Replay the live policy using only first events observed by the current look."""
    limit = costs.sum(axis=0)*1024
    used = np.zeros_like(hit)
    active = np.ones_like(hit,dtype=bool)
    previous = 0
    for size in sizes:
        step = size-previous
        available = next_block(active,costs,limit-used@costs,step)
        advance = active & (available[:,None]>=step)
        if not advance.any():
            break
        used += advance*step
        active = advance & resolved & ((stop==0) | (stop>used))
        previous = size
    assert np.all(used@costs <= limit) and np.all(used>=sizes[0])
    return (hit>0) & (hit<=used), used
