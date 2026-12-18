"""Compare whole-score and device-wise tests on identical balanced permutations."""
from copy import deepcopy
from unittest.mock import patch
import numpy as np
from scipy.special import ndtri, ndtr
import staged_scores
from matched_mergers import methods, pvalues
from power_budget import balanced_tail, pilot_plan, conditional_counts, projected_information, quantized
from joint_evidence import weighted_holm


def compare_scores(observations, codes, weights, reference, rng):
    # Copy the order generator so the pooled tail and the three marginal
    # tails condition on identical shuffles. Score reversal gives the other
    # inclusive tail and hence the mass of ties for exact random ranks.
    pooled = balanced_tail(observations, codes, deepcopy(rng))
    separate = []
    for pair, code in zip(observations, codes, strict=True):
        lower = balanced_tail([pair], [-code], deepcopy(rng))
        upper = balanced_tail([pair], [code], rng)
        assert (lower + upper >= 1-1e-9).all()
        separate.append((1-lower, upper))
    left, right = (np.column_stack(values) for values in zip(*separate, strict=True))
    p = left + rng.random(left.shape) * (right-left)
    p = np.clip(p, 1e-15, np.nextafter(1., 0.))
    result = {'pooled': pooled, 'stouffer': ndtr(ndtri(p) @ weights)}
    for name, values in methods(p, rng):
        result[name] = pvalues(values, reference[name], rng.random(len(pooled)))
    return result


def compare(rows, mask, quota, size, key):
    prices = np.stack([row[5] for row in rows])
    info = np.array([projected_information(row[4], quantized(row[4])) for row in rows])
    initial, weights = pilot_plan(info, prices, quota, .05)

    def planned(strength, price, n):
        np.testing.assert_array_equal(strength, info)
        np.testing.assert_array_equal(price, prices)
        assert n == quota
        return 2 * initial

    def schedule(pilot, price, limit, p):
        return conditional_counts(pilot, price, limit, p, info, weights, .05)

    def combine(first, second):
        z = (ndtri(np.maximum(first, 1e-15)) + ndtri(np.maximum(second, 1e-15))) / np.sqrt(2.)
        return weighted_holm(np.minimum(1., np.minimum(5*first, 1.25*ndtr(z))), weights)

    # Each worker runs one panel. Reuse the frozen shared-count experiment.
    with (patch.object(staged_scores, 'allocate', planned), patch.object(staged_scores, 'followup', schedule),
          patch.object(staged_scores, 'combine', combine), patch.object(staged_scores, 'scores', compare_scores)):
        yield from staged_scores.compare_stages(rows, mask, quota, size, ('balanced', *key))
