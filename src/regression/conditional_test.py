"""Conditional two-sample Monte Carlo tests for counts with equal arm sizes."""
import numpy as np


def permutations(pooled, size, rng, count):
    # Given the pooled histogram, the first arm is a simple random sample.
    # Sequential hypergeometric draws are exact and avoid expanding bitstrings.
    remaining = np.full((count, len(pooled)), size, dtype=int)
    population = np.full(len(pooled), 2 * size, dtype=int)
    for hits in pooled.T[:-1]:
        population -= hits
        chosen = rng.hypergeometric(hits, population, remaining)
        remaining -= chosen
        yield 2 * chosen - hits
    yield 2 * remaining - pooled[:, -1]


def tests(a, b, rng, draws=99):
    sizes = a.sum(1)
    size = int(sizes[0])
    assert (sizes == size).all() and (b.sum(1) == size).all()
    pooled = a + b
    positive = pooled.sum(axis=0) > 0
    pooled = pooled[:, positive]
    observed = (a - b)[:, positive]
    chi = np.zeros((draws + 1, len(a)))
    tv = np.zeros_like(chi)
    l2 = np.zeros_like(chi)
    for i, reference in enumerate(permutations(pooled, size, rng, draws)):
        delta = np.vstack([observed[:, i], reference])
        chi += delta ** 2 / np.maximum(1, pooled[:, i])
        tv += abs(delta)
        l2 += delta ** 2
    for name, values in [('pearson', chi), ('tv', tv), ('l2', l2)]:
        # Random ranks break ties symmetrically, including degenerate samples.
        tie = np.round(values - values[0], 12)
        rank = (tie > 0).sum(axis=0) + rng.random(len(a)) * (tie == 0).sum(axis=0)
        yield name, (rank < .05 * (draws + 1)).mean()


def check():
    rng = np.random.default_rng(374865)
    for p in [[1., 0.], [.8, .05, .05, .1], np.full(32, 1 / 32)]:
        left, right = rng.multinomial(64, p, (2, 2000))
        for _, alarm in tests(left, right, rng):
            assert .025 < alarm < .075
    a = np.tile([64, 0], (10, 1))
    assert all(rate == 1 for _, rate in tests(a, a[:, ::-1], rng))
