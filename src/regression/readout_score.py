"""Construct an output score from a nominal readout channel before sampling."""
from copy import copy
import numpy as np
from qiskit.quantum_info import Statevector
from wide_score import adapt, lookup, dense_midpoint, predict


def smooth(table, width, flip=.025):
    # A common symmetric rate is used for every wire, independent of the
    # asymmetric and wire-specific channels in the execution adapter.
    result = table.reshape((2,)*width)
    for i in range(width):
        result = (1-flip)*result + flip*np.flip(result,axis=i)
    return result.ravel()


def midpoint_mass(direction, keys):
    # Reuse the same grouped contraction with the state in both channels.
    state, mapping = direction
    paired = copy(state)
    paired.sites = state.sites.copy()
    paired.sites[state.center] = np.repeat(state.sites[state.center][:1],2,axis=0)
    return lookup((paired,mapping),keys)/2


def forecast(path):
    width = path.template.num_qubits
    if not 2 <= width <= 16:
        raise ValueError('Expected two through sixteen qubits')
    base = predict(path)
    if base is None:
        raise ValueError('A fully observed one- and two-qubit gate circuit is required')
    best, rank = adapt(path, base)
    dense = best[0].loss > .05
    if dense:
        slope = dense_midpoint(path)
        mid = (path.start+path.stop)/2
        circuit = path.template.assign_parameters(mid).remove_final_measurements(inplace=False)
        wires = sorted(best[1],key=best[1].get)
        density = Statevector.from_instruction(circuit).probabilities(qargs=wires)
    else:
        keys = np.arange(2**width)
        slope = lookup(best,keys)
        density = midpoint_mass(best,keys)
    # Fisher score with ridge regularization to limit leverage of very rare words.
    mass = smooth(density,width)
    signal = smooth(slope,width)
    prior = signal/(mass+.05/len(mass))
    return dict(slope=slope,signal=signal,prior=prior,rank=rank,dense=dense,loss=best[0].loss)


def score_histogram(keys,counts,n,prediction):
    slope,signal,prior = [prediction[f][keys] for f in ('slope','signal','prior')]
    empirical = slope/(1.+counts+.15*n/len(prediction['slope']))
    smoothed = signal/(1.+counts+.15*n/len(prediction['slope']))
    return np.column_stack([empirical,smoothed,prior])
