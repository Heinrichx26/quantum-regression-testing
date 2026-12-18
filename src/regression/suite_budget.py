"""Distribute a regression suite budget from code and compiler resource counts."""
import numpy as np
from readout_score import forecast


def information(raw, scale, cx):
    """Approximate squared signal per shot along the joint change direction."""
    model = forecast(raw)
    gap = np.linalg.norm(raw.stop-raw.start) / scale
    contraction = np.exp(-.014 * cx)
    return max(0., float(model['signal'] @ model['prior'])) * (gap*contraction)**2 / 2


def distribute(strength, costs, cap=1024):
    """Maximize the minimum predicted noncentrality subject to resource budgets."""
    information = np.asarray(strength, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if (costs.ndim != 2 or information.shape != (len(costs),) or not isinstance(cap,int)
            or cap < 16 or (information < 0).any() or (costs < 0).any()
            or not np.isfinite(information).all() or not np.isfinite(costs).all()):
        raise ValueError('Invalid per-case information or gate counts')
    resources = np.column_stack([np.ones(len(costs)),costs])
    budget = resources.sum(axis=0)*cap
    active = information > 1e-12
    # Hold zero-slope cases at their original allotment. A flat tangent can
    # coexist with a third-order difference. All cases retain a coverage floor.
    low,high = 0.,float(information.max(initial=0.)*cap*32)
    allocation = np.full(len(costs),cap,dtype=int)
    for _ in range(60):
        level = (low+high)/2
        proposed = allocation.copy()
        proposed[active] = np.ceil(np.clip(level/information[active],cap//4,cap*16)).astype(int)
        if np.all(proposed @ resources <= budget):
            low = level
            allocation = proposed
        else:
            high = level
    return allocation
