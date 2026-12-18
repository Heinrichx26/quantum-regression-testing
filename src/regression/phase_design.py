"""Plan native readouts from compiler phases before observing any measurements."""
from functools import lru_cache
import numpy as np


def ramps(angles, cells):
    amplitudes = np.exp(1j * np.outer(angles, np.arange(cells)))
    return amplitudes[:, :, None] * amplitudes[:, None, :].conj()


def channel_bound(error):
    """Bound total variation for every incoming state and common terminal channel.

    An affine combination of phase ramps has trace-preserving coefficients.
    The error on rho is the Schur product of error with rho. Split the
    Hermitian error into positive and negative parts. Their Schur products
    with rho are positive, and their summed traces are bounded by the
    largest diagonal entry of |error|. Half this bound controls any event.
    """
    values, vectors = np.linalg.eigh(error)
    diagonal = np.einsum('...ij,...j->...i', abs(vectors)**2, abs(values))
    return diagonal.max(axis=-1) / 2


def fit(target, basis, n, alpha):
    """Choose the least conservative affine ridge estimate per requested phase."""
    count, cells, _ = basis.shape
    X = basis.reshape(count, -1)
    Y = target.reshape(len(target), -1)
    gram = (X @ X.conj().T).real / cells**2
    rhs = (Y @ X.conj().T).real / cells**2
    scale = np.sqrt(np.log(2 * len(target) * cells / alpha) / (2*n))
    costs = np.full(len(Y), np.inf)
    selected = np.empty_like(rhs)
    bounds = np.empty(len(Y))
    for penalty in np.geomspace(1e-10, .1, 10):
        system = gram + penalty * np.eye(count)
        solution = np.linalg.solve(system, np.vstack((rhs, np.ones(count))).T).T
        weights = solution[:-1]
        correction = solution[-1] / solution[-1].sum()
        weights += (1 - weights.sum(axis=1, keepdims=True)) * correction
        difference = target - (weights @ X).reshape(target.shape)
        bias = channel_bound(difference)
        radius = bias + scale * np.linalg.norm(weights, axis=1)
        improve = radius < costs
        costs[improve] = radius[improve]
        bounds[improve] = bias[improve]
        selected[improve] = weights[improve]
    np.testing.assert_allclose(selected.sum(1), 1., atol=1e-12, rtol=0)
    return costs, selected, bounds


@lru_cache(maxsize=16)
def design(angles, cap, cells=8, alpha=.05):
    """Compare acquisition plans by mean simultaneous radius, independent of outcomes."""
    # Cut the circle at its largest vacant arc, including when phases wrap.
    unique, inverse = np.unique(np.mod(angles, 2*np.pi), return_inverse=True)
    gaps = np.diff(np.r_[unique, unique[0] + 2*np.pi])
    start = unique[(gaps.argmax()+1) % len(unique)]
    length = 2*np.pi - gaps.max()
    target = ramps(angles, cells)
    best = np.inf
    if cap >= len(unique):
        best = np.sqrt(np.log(2*len(angles)*cells/alpha) / (2*(cap//len(unique))))
        plan = unique, np.eye(len(unique))[inverse], np.zeros(len(angles))
    for count in range(2, min(2*cells-1, cap, len(unique))+1):
        nodes = (1 - np.cos(np.pi * (np.arange(count)+.5)/count)) / 2
        points = start + length * nodes
        radius, weights, bias = fit(target, ramps(points, cells), cap//count, alpha)
        if radius.mean() < best:
            best = radius.mean()
            plan = points, weights, bias
    if not np.isfinite(best):
        raise ValueError('Insufficient shots for a phase comparison')
    points, weights, bias = plan
    coefficients = weights[:, :, None, None] * np.eye(cells)[None, None, :, :]
    return points, coefficients, bias
