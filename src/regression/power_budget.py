"""Budgeted regression using weighted simultaneous bounds and conditional allocation."""
import numpy as np
from scipy.special import expit, ndtr, ndtri
from balanced_permutation import balanced_tail
from joint_budget import allocate, projected_information, quantized
from joint_evidence import weighted_holm


def pilot_plan(info, prices, quota, alpha, pilot_cap=None):
    """Equalize the predicted power margin at precommitted weighted cutoffs."""
    uniform = allocate(info, prices, quota)
    limit = prices.sum(0) * quota
    burden = uniform * np.max(prices / np.where(limit > 0, limit, 1), axis=1)
    weights = .1 / len(info) + .9 * burden / burden.sum()
    active = info * quota * len(info) >= 1
    budget = limit / 2 if pilot_cap is None else np.minimum(limit / 2, pilot_cap)
    # For a fixed margin m, every informative case must reach a predicted
    # shift of critical + m. This gives componentwise minimal integer costs.
    critical = -ndtri(.8 * alpha * weights[active])
    rate = info[active] / 2
    floor = quota // 8
    pilot = np.full(len(info), floor)
    if (pilot @ prices > budget).any():
        raise ValueError('Pilot resource cap cannot cover the minimum sample')
    if not active.any():
        return pilot, weights
    low = -critical.max()
    # A plan already predicting 99 percent power can release its surplus.
    high = min(-ndtri(.01), np.sqrt(quota * len(info) * rate.min()))
    for _ in range(52):
        margin = (low + high) / 2
        required = np.maximum(0, margin + critical)**2 / (2 * rate)
        trial = np.full(len(info), floor)
        trial[active] = np.maximum(floor, np.ceil(required)).astype(int)
        if (trial @ prices <= budget).all():
            low = margin
            pilot = trial
        else:
            high = margin
    return pilot, weights


def conditional_counts(initial, prices, limit, first, info, weights, alpha):
    """Find the least expensive integer action at a common conditional risk bound."""
    early = weighted_holm(np.minimum(1., first * (.25 / alpha)), weights)
    pending = ~early & (info > 0)
    remaining_weight = (pending @ weights)[:, None]
    share = weights / np.maximum(remaining_weight, weights)
    critical = -ndtri(.8 * alpha * share)
    z = -ndtri(np.clip(first, 1e-15, 1-1e-15))
    rate = info / 2
    shift = np.sqrt(initial * rate)
    posterior = expit(shift * z - .5 * shift**2) * pending
    target = np.sqrt(2) * critical - z
    balance = limit - initial @ prices
    if (balance < 0).any():
        raise ValueError('Initial allocation exceeds the resource cap')
    # Invert the predicted miss curve instead of enumerating block sizes.
    # A risk bound at least as high as the pilot posterior permits stopping.
    lower = np.full(len(first), 1e-6)
    upper = np.ones(len(first))
    result = np.zeros_like(first, dtype=np.int64)
    for _ in range(38):
        bound = (lower + upper) / 2
        need = posterior > bound[:, None]
        fraction = bound[:, None] / np.maximum(posterior, bound[:, None])
        delta = np.maximum(0., target - ndtri(fraction))
        proposed = np.ceil(delta**2 / np.maximum(rate, 1e-15))
        proposed = np.where(need, np.maximum(1, proposed), 0)
        fits = (proposed @ prices <= balance).all(axis=1)
        upper = np.where(fits, bound, upper)
        lower = np.where(fits, lower, bound)
        result[fits] = proposed[fits].astype(np.int64)
    return result


def run_power(signals, prices, sample, rng, repeats=1, n=64, alpha=.05, limits=None):
    """Request fresh balanced counts only after fixing the plan for each stage."""
    prices = np.asarray(prices, dtype=float)
    if (not signals or repeats < 1 or n < 8 or int(n) != n or not 0 < alpha <= .05
            or prices.ndim != 2 or len(prices) != len(signals) or (prices < 0).any()
            or not np.isfinite(prices).all() or (prices.sum(1) <= 0).any()):
        raise ValueError('Expected aligned costs, positive sample sizes and a valid error rate')
    codes = [quantized(s) for s in signals]
    info = np.array([projected_information(s, c) for s, c in zip(signals, codes, strict=True)])
    limit = n * prices.sum(0)
    pilot_cap = None
    if limits is not None:
        # External replay budgets are declared before receiving any counts.
        pilot_cap, total_cap = (np.asarray(cap, dtype=float) for cap in limits)
        if (pilot_cap.shape != limit.shape or total_cap.shape not in (limit.shape, (repeats, len(limit)))
                or not np.isfinite(pilot_cap).all() or not np.isfinite(total_cap).all()
                or (pilot_cap > total_cap).any()):
            raise ValueError('Expected a common pilot cap and feasible total budgets')
        limit = np.minimum(limit, total_cap)
        # Reserve a quarter of a tight external allowance for independent
        # confirmation, subject to the minimum pilot coverage of each case.
        worst = limit if limit.ndim == 1 else limit.min(axis=0)
        floor = (int(n) // 8) * prices.sum(0)
        pilot_cap = np.minimum(pilot_cap, np.maximum(floor, .75 * worst))
    initial, weights = pilot_plan(info, prices, int(n), alpha, pilot_cap)

    def evaluate(i, stage, selected, count):
        pairs = list(sample(i, stage, selected, count))
        if len(pairs) != len(codes[i]) or any(a.shape[0] != len(selected) or (a.sum(1) != count).any()
                                              for pair in pairs for a in pair):
            raise ValueError('The sampler did not serve the requested counts')
        return balanced_tail(pairs, codes[i], rng)

    rows = np.arange(repeats)
    first = np.column_stack([evaluate(i, 0, rows, m) for i, m in enumerate(initial)])
    extra = conditional_counts(initial, prices, limit, first, info, weights, alpha)
    assert ((initial + extra) @ prices <= limit).all()
    second = np.ones_like(first)
    for i, column in enumerate(extra.T):
        for m in np.unique(column[column > 0]):
            selected = np.flatnonzero(column == m)
            second[selected, i] = evaluate(i, 1, selected, m)
    z = (ndtri(np.maximum(first, 1e-15)) + ndtri(np.maximum(second, 1e-15))) / np.sqrt(2.)
    combined = np.minimum(5 * first, 1.25 * ndtr(z))
    decisions = weighted_holm(np.minimum(1., combined * (.05 / alpha)), weights)
    return decisions, initial, extra, first, second
