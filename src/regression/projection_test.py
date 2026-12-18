"""Conditional randomization of a program-derived direction and a fallback statistic."""
import numpy as np
from conditional_test import permutations


def standardize(values):
    scale = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(scale > 1e-10, scale, 1.)


def reject(values, alpha):
    # Include the observed statistic in the denominator. Count ties conservatively.
    return (values >= values[0] - 1e-10).mean(axis=0) <= alpha


def tests(left, right, direction, rng, draws=99, alpha=.05):
    size = left.sum(axis=1)
    if not (np.all(size == size[0]) and np.all(right.sum(axis=1) == size)):
        raise ValueError('Equal arm sizes required')
    pooled = left + right
    keys = np.flatnonzero(pooled.sum(axis=0))
    total = pooled[:, keys]
    observed = (right - left)[:, keys]
    state, output = direction
    forecast = state.score(keys, output)
    magnitude = np.linalg.norm(forecast)
    # Stabilize the inverse pooled masses for rarely observed outputs.
    slope = forecast / max(1e-12, magnitude) if magnitude > 1e-10 else np.zeros_like(forecast)
    weights = slope / (total + 1. + .15 * size[:, None] / pooled.shape[1])
    chi = np.zeros((draws+1, len(size)))
    projection = np.zeros_like(chi)
    for i, reference in enumerate(permutations(total, int(size[0]), rng, draws)):
        contrast = np.vstack([observed[:, i], reference])
        chi += contrast**2 / np.maximum(1, total[:, i])
        projection += contrast * weights[:, i]
    # The normalizers use the observed and randomized rows symmetrically.
    # Rank the combined statistic once to account for both choices.
    z = standardize(projection)
    omnibus = standardize(chi)
    combined = np.maximum(z, omnibus - 1.25) if magnitude > 1e-10 else omnibus
    return {key: float(reject(table, alpha).mean()) for key, table in
            [('pearson', chi), ('projection', projection), ('combined', combined)]}


def sample(pair, size, repeats, direction, rng, draws=99, alpha=.05):
    a, b = [rng.multinomial(size, p, repeats) for p in pair]
    return tests(a, b, direction, rng, draws, alpha)
