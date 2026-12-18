"""Exact sign randomization after uniformly pairing independent shots on each device."""
from functools import lru_cache
import numpy as np
from scipy.fft import irfft, next_fast_len
from scipy.special import ndtr


def quantized(signals, levels=8):
    """A common score unit preserves relative signal sizes across the devices."""
    scores = []
    for slope, center in signals:
        z = slope / (2*center + .06/len(center))
        scores.append(np.arctanh(np.clip(z,-.98,.98)))
    scale = max(1e-10, max(np.max(abs(s)) for s in scores))
    return [np.rint(s*levels/scale).astype(int) for s in scores]


def pair_gaps(counts, signal_scores, rng):
    """Reconstruct unordered observations and choose a uniform within-device matching."""
    gaps = []
    for (a,b), scores in zip(counts, signal_scores, strict=True):
        if a.shape != b.shape or not (a.sum(1)==b.sum(1)).all() or not (a.sum(1)==a[0].sum()).all():
            raise ValueError('Expected balanced arm sizes on each device')
        x,y = [np.repeat(np.tile(scores,len(row)),row.ravel()).reshape(len(row),-1) for row in (a,b)]
        gaps.append(rng.permuted(y,axis=1)-x)
    return np.column_stack(gaps)


@lru_cache(maxsize=24)
def kernel(size, width):
    # Each nonzero absolute gap d contributes (1 + z**d)/2 to the null law.
    indices = np.arange(1,width+1)[:,None]*np.arange(size//2+1)
    factors = (1+np.exp(-2j*np.pi*(indices%size)/size))/2
    return np.log(factors)


def tail(gaps, random):
    """Invert the probability generating polynomial without circular wraparound."""
    absolute = np.abs(gaps)
    width = int(absolute.max())
    if not width:
        return random.copy()
    total = absolute.sum(1)
    observed = np.maximum(0,gaps).sum(1)
    size = next_fast_len(int(total.max())+1,real=True)
    rows = np.arange(len(gaps))
    index = absolute + rows[:,None]*(width+1)
    histogram = np.bincount(index.ravel(),minlength=len(rows)*(width+1)).reshape(len(rows),-1)
    spectrum = np.exp(histogram[:,1:] @ kernel(size,width))
    law = irfft(spectrum,n=size,axis=1)
    if law.min() < -1e-9 or np.max(abs(law.sum(1)-1.))>1e-9:
        raise ArithmeticError('Unstable randomization polynomial')
    strict = (law*(np.arange(size)>observed[:,None])).sum(1)
    return np.clip(strict+random*law[rows,observed]+1e-11,0.,1.)


def power_weights(information, n):
    """Allocate alpha by equalizing marginal power under a Gaussian shift forecast."""
    mu = np.sqrt(np.maximum(n*information/2,1e-15))
    # The derivative of normal power in alpha is exp(mu*z_alpha - mu**2/2).
    # Keep a uniform reserve even for comparisons with negligible predicted signal.
    low, high = -float(mu.min()**2), 32.
    for _ in range(64):
        middle = (low+high)/2
        mass = ndtr(-mu/2-middle/mu)
        if mass.sum() > .05:
            low = middle
        else:
            high = middle
    if mass.sum() < 1e-15:
        return np.full(len(mu),1/len(mu))
    return .1/len(mu) + .9*mass/mass.sum()
