"""Signed interpolation of finite differences on a bounded Fourier spectrum."""
import numpy as np


def nodes(start, stop, degree):
    # Sine basis at half-grid points. Only the last column has squared norm r.
    half = (stop-start)/2
    middle = (stop+start)/2
    grid = np.pi*(np.arange(degree)+.5)/degree
    coeff = 2*np.sin(np.arange(1,degree+1)*half)/degree
    coeff[-1] /= 2
    weights = np.sin(np.outer(grid,np.arange(1,degree+1))) @ coeff
    scale = float(abs(weights).sum())
    if scale < 1e-13:
        return 0., [(1.,start,start)]
    if scale >= 1:
        return 1., [(1.,start, stop)]
    # Each arm independently draws the node for each shot, then discards its label.
    signed = np.copysign(grid,weights)
    return scale, list(zip(abs(weights)/scale,middle-signed,middle+signed))


def interventions(start,stop,degree):
    scale, probe = nodes(start,stop,degree)
    middle = (start+stop)/2
    single = {'single_shift':[(1.,middle-np.pi/2,middle+np.pi/2)]} if degree>1 else {}
    return scale, {**single,'direct':[(1.,start,stop)], 'probe':probe,
                   'one_side':[(1.,start,start+np.pi)],
                   'derivative':[(1.,start-np.pi/2,start+np.pi/2)]}


def integrate(table, terms):
    left = sum(prob*table[a] for prob,a,b in terms)
    right = sum(prob*table[b] for prob,a,b in terms)
    return np.stack((left,right))
