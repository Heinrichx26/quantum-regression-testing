"""Budgeted odd interpolation of a patch along its simultaneous parameter path."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.stats import binom


@dataclass
class Schedule:
    kind: str
    n: int
    scale: float
    weights: np.ndarray
    pairs: np.ndarray
    bias: float = 0.


@lru_cache(None)
def grid(k):
    # Coefficients of sin(a*x) on sin(u*x), u=(j+1/2)*pi, 0<=x<=1,
    # are (-1)^j 2 a cos(a)/(u^2-a^2). Avoid coincident poles.
    u = np.pi*(np.arange(k)+.5)
    a = np.outer(.501 + .008*np.arange(61), u)
    matrix = 2*a[:,None,:]*np.cos(a[:,None,:])/(u[None,:,None]**2-a[:,None,:]**2)
    stable = np.linalg.cond(matrix) < 1e6
    return u, a[stable], np.linalg.inv(matrix[stable])


def fit_nodes(bandwidth, k):
    u, a, inverse = grid(k)
    target = 2*bandwidth*np.cos(bandwidth)/(u**2-bandwidth**2)
    coefficients = inverse @ target
    # Matching the first k coefficients leaves a rational error in z=u^2.
    # Its degree-k numerator has roots u_0^2,...,u_{k-1}^2, and all poles
    # lie below u_k^2. The tail therefore alternates in sign. At x=1 the
    # sine basis has exactly those signs, so the absolute sum is attained.
    error = abs(np.sin(bandwidth) - (np.sin(a)*coefficients).sum(axis=1)) + 1e-8
    return a/bandwidth, coefficients, error


def allocate(path, charge, cap=1024):
    """Select the design before drawing measurements, using only angles and cost."""
    delta = (path.stop-path.start)/2
    bandwidth = abs(delta).sum()
    center = (path.stop+path.start)/2
    if not len(delta):
        return Schedule('equal', 0, 0., np.array([]), np.array([]))
    best = Schedule('direct', cap, 1., np.ones(1), np.array([[path.start, path.stop]]))
    efficiency = 1.
    scale, weights, pairs = path.settings()
    n = cap-(len(weights)-1)*charge
    if n >= 8 and np.sqrt(n/cap) > scale:
        best = Schedule('exact', n, scale, weights, pairs)
        efficiency = np.sqrt(n/cap)/scale
    if charge == 0 or bandwidth >= 1. or bandwidth < 1e-10:
        return best
    for k in range(1, min(12, 1+(cap-8)//charge)+1):
        n = cap-(k-1)*charge
        times, coefficients, error = fit_nodes(bandwidth, k)
        scales = abs(coefficients).sum(axis=1)
        biases = error / scales
        # Design heuristic accounts for binarizing the output and the null margin.
        gains = .82*np.sqrt(n/cap)/(scales*(1+np.sqrt(n)*biases))
        pick = gains.argmax()
        if gains[pick] > efficiency:
            efficiency = gains[pick]
            shifts = np.outer(np.copysign(times[pick], coefficients[pick]), delta)
            best = Schedule('sparse', n, scales[pick], abs(coefficients[pick])/scales[pick],
                            np.stack([center-shifts, center+shifts], axis=1), biases[pick])
    return best


def sparse_test(left, right, direction, bias):
    # For fixed region A, X = right(A) + left(A^c) is a sum of independent
    # Bernoulli trials. At endpoint equality its mean is at most n*(1+bias).
    # Hoeffding's binomial comparison applies in the upper tail above mean + 1.
    n = left.sum(axis=1)
    assert np.array_equal(right.sum(axis=1), n) and 0 <= bias <= 1
    state, output = direction
    keys = np.flatnonzero((left+right).sum(axis=0))
    positive = state.score(keys, output) > 1e-12
    hits = n + (right[:, keys]-left[:, keys])[:, positive].sum(axis=1)
    p_value = binom.sf(hits-1, 2*n, (1+bias)/2)
    return float(((hits-1 >= n*(1+bias)) & (p_value <= .05)).mean())
