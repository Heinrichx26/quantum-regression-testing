"""Use the effective information of a whole suite to plan follow-up testing."""
import numpy as np
from scipy.special import ndtr, ndtri
from power_budget import (pilot_plan, conditional_counts, quantized, projected_information,
                          weighted_holm, balanced_tail, run_power)


def forecast(signals, quota):
    codes = [quantized(s) for s in signals]
    info = np.array([projected_information(s, c) for s, c in zip(signals, codes, strict=True)])
    # Even assigning the entire shot budget to a single comparison gives
    # at most this information. Use the pilot's resolution criterion again
    # when deciding which risks can be reduced by additional measurements.
    weak = (info > 0) & (info * quota * len(info) < 1.)
    return codes, info, weak


def run_regression(signals, prices, sample, rng, repeats=1, n=64, alpha=.05, limits=None):
    """Test every pilot, then allocate independent counts to resolvable risks."""
    codes, info, weak = forecast(signals, n)
    if not weak.any():
        return run_power(signals, prices, sample, rng, repeats, n, alpha, limits)
    prices = np.asarray(prices, dtype=float)
    if (repeats < 1 or n < 8 or int(n) != n or not 0 < alpha <= .05 or prices.ndim != 2
            or len(prices) != len(signals) or (prices < 0).any() or not np.isfinite(prices).all()
            or (prices.sum(1) <= 0).any()):
        raise ValueError('Invalid measurement costs or experiment size')
    limit = n * prices.sum(0)
    cap = None
    if limits is not None:
        first_cap, total_cap = (np.asarray(c, dtype=float) for c in limits)
        if (first_cap.shape != limit.shape or total_cap.shape not in (limit.shape, (repeats, len(limit)))
                or not np.isfinite(first_cap).all() or not np.isfinite(total_cap).all()
                or (first_cap > total_cap).any()):
            raise ValueError('Invalid replay limits')
        limit = np.minimum(limit, total_cap)
        worst = limit if limit.ndim == 1 else limit.min(axis=0)
        cap = np.minimum(first_cap, np.maximum((int(n)//8)*prices.sum(0), .75*worst))
    initial, weights = pilot_plan(info, prices, int(n), alpha, cap)

    def observe(i, stage, selected, count):
        pairs = list(sample(i, stage, selected, count))
        if len(pairs) != len(codes[i]) or any(a.shape[0] != len(selected) or (a.sum(1) != count).any()
                                              for pair in pairs for a in pair):
            raise ValueError('Expected the requested number of counts from every device')
        return balanced_tail(pairs, codes[i], rng)

    rows = np.arange(repeats)
    pilot = np.column_stack([observe(i, 0, rows, m) for i, m in enumerate(initial)])
    extra = conditional_counts(initial, prices, limit, pilot, np.where(weak, 0., info), weights, alpha)
    assert ((initial+extra) @ prices <= limit).all() and not extra[:, weak].any()
    second = np.ones_like(pilot)
    for i, column in enumerate(extra.T):
        for m in np.unique(column[column > 0]):
            selected = np.flatnonzero(column == m)
            second[selected, i] = observe(i, 1, selected, m)
    z = (ndtri(np.maximum(pilot, 1e-15)) + ndtri(np.maximum(second, 1e-15))) / np.sqrt(2.)
    adjusted = np.minimum(5*pilot, 1.25*ndtr(z)) * (.05/alpha)
    return weighted_holm(np.minimum(1., adjusted), weights), initial, extra, pilot, second
