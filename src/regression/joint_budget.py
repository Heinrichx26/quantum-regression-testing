"""Preallocate matched shots under per-device ceilings before observing any counts."""
import numpy as np
from paired_randomization import quantized, power_weights, pair_gaps, tail
from joint_evidence import fixed_evidence, weighted_holm
from controller_study import holm
from matched_mergers import methods, pvalues
from scipy.special import ndtr, ndtri


def projected_information(signals, scores):
    """Noncentrality per matched shot for a sum of fixed integer contrasts."""
    drift, variance = 0., 0.
    for (slope, center), score in zip(signals,scores,strict=True):
        drift += slope @ score
        variance += center @ (score - center @ score)**2
    if variance <= 1e-14 or drift <= 0:
        return 0.
    return drift**2 / variance


def allocate(information, prices, n):
    """Maximize the minimum predicted information on informative comparisons.

    Each test receives a quarter of the uniform quota. The feasible joint
    information level is monotone, even with integer shot counts. Costs are
    kept separate across devices. All policies use the same circuit settings.
    """
    if n < 4 or np.any(prices < 0) or np.any(information < 0) or not np.isfinite(information).all():
        raise ValueError('Invalid joint allocation inputs')
    limit = n * prices.sum(0)
    resolved = information * n * len(information) >= 1.
    if not resolved.any():
        return np.full(len(information),n)
    floor = n // 4
    low, high = 0., n * len(information) * np.min(information[resolved])
    counts = np.full(len(information),floor)
    for _ in range(60):
        middle = (low+high)/2
        candidate = np.full(len(information),floor)
        candidate[resolved] = np.maximum(floor,np.ceil(middle/information[resolved])).astype(int)
        if (candidate @ prices <= limit).all():
            low = middle
            counts = candidate
        else:
            high = middle
    assert (counts @ prices <= limit).all()
    return counts


def draw_counts(pair, n, mask, rng):
    left = rng.multinomial(n,pair[0],len(mask))
    right = rng.multinomial(n,pair[1],len(mask))
    if mask.any():
        right[mask] = rng.multinomial(n,pair[0],mask.sum())
    return left, right


def local(raw, signals, scores, rng):
    p, _, projected, _ = zip(*(fixed_evidence(counts,signal,rng)
                             for counts,signal in zip(raw,signals,strict=True)),strict=True)
    gaps = pair_gaps(raw,scores,rng)
    exact = tail(gaps,rng.random(len(gaps)))
    # A point mass at zero supplies no evidence in either direction.
    exact[~np.any(gaps,axis=1)] = 1.
    return np.stack(p,axis=-1), projected, exact


def decisions(samples, information, counts, reference, rng):
    p, projected, exact = (np.stack(part) for part in zip(*samples,strict=True))
    k, repeats, devices = p.shape
    budget = power_weights(information,counts)
    scale = np.linalg.norm(projected,axis=1,keepdims=True)
    weights = np.divide(projected,scale,out=np.full_like(projected,1/np.sqrt(devices)),where=scale>1e-9)
    stouffer = ndtr((ndtri(p)*weights[:,None,:]).sum(-1)).T
    flags = {'joint':weighted_holm(exact.T,budget),'uniform_alpha':holm(exact.T),
             'stouffer':weighted_holm(stouffer,budget)}
    for name,values in methods(p.reshape(-1,devices),rng):
        ranks = pvalues(values,reference[name],rng.random(len(values)))
        flags[name] = weighted_holm(ranks.reshape(k,repeats).T,budget)
    return flags
