"""Joint fixed-horizon test for independent devices using all observed output words."""
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from scipy.stats import hypergeom
from pooled_evidence import MASS, update
from priority_budget import strength, allocate
from controller_study import holm
from paired_randomization import power_weights


def fixed_evidence(counts, signal, rng):
    """Use one balanced multinomial sample for the exact tail and conditional evidence."""
    left, right = counts
    n = left[0].sum()
    event = signal[0] > 0
    a, b = left[:,event].sum(1), right[:,event].sum(1)
    upper = hypergeom.sf(b,2*n,a+b,n)
    mass = hypergeom.pmf(b,2*n,a+b,n)
    p = np.clip(upper+rng.random(len(a))*mass,1e-300,np.nextafter(1.,0.))
    odds = update(left, right, signal, np.zeros_like(left))
    slope, center = signal[:,event].sum(1)
    predicted = slope / np.sqrt(max(center*(1-center),1e-16))
    return p, odds, predicted, float(strength(signal))


def weighted_holm(p, weight):
    """Weights depend only on the compiled design, with simultaneous level .05."""
    if (weight<=0).any() or not np.isfinite(weight).all():
        raise ValueError('All comparisons require finite positive weight')
    scaled = p / weight
    order = scaled.argsort(axis=1,kind='stable')
    remaining = weight[order][:,::-1].cumsum(axis=1)[:,::-1]
    passed = np.take_along_axis(scaled,order,axis=1)*remaining <= .05
    flags = np.empty_like(passed)
    np.put_along_axis(flags,order,np.logical_and.accumulate(passed,axis=1),axis=1)
    return flags


def combine(p, odds, projected, information, randomization, n):
    """Devices are conditionally independent. Average over a common tilt scale."""
    norm = np.linalg.norm(projected,axis=1,keepdims=True)
    weights = np.divide(projected,norm,out=np.full_like(projected,1/np.sqrt(p.shape[-1])),where=norm>1e-9)
    weighted = ndtr((ndtri(p)*weights[:,None,:]).sum(-1)).T
    magnitude = information.sum(axis=1)
    cut, _ = allocate(magnitude/2, magnitude, True)
    merged = logsumexp(odds.sum(axis=2), b=MASS, axis=-1)
    tail = np.exp(-np.maximum(merged,0.)).T
    reserve = power_weights(magnitude,n)
    flags = {'weighted_stouffer':holm(weighted), 'stouffer_allocated':weighted_holm(weighted,1/cut),
             'stouffer_power':weighted_holm(weighted,reserve), 'full_uniform':holm(tail),
             'full_allocated':weighted_holm(tail,1/cut), 'random_uniform':holm(randomization),
             'random_allocated':weighted_holm(randomization,1/cut),
             'joint':weighted_holm(randomization,reserve)}
    return flags, reserve
