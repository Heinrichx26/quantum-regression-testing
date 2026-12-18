"""Check a symmetry bound before choosing the direct or amplified branch."""
import numpy as np
from patch_test import intervention
from specialize import specialize
from blind_route import terminal
from phase_reflection import reflection_axis, reduce_controls
from release_batch import compile_release
from regression_batch import run_suite


TOLERANCE = 1e-11


def upper_bound(left, right):
    """Bound ideal total variation for a phase pair reflected around its axis."""
    if not (terminal(left) and terminal(right)):
        return 1.
    _, change = intervention(left,right)
    if change is None or change.occurrences != 1:
        return 1.
    circuit = reduce_controls(specialize(change.circuit))
    if not circuit.num_parameters:
        return 0.
    symmetry = reflection_axis(circuit)
    if symmetry is None:
        return 1.
    axis, residual = symmetry
    # Opposite extrema differ by at most one in total variation. The sine
    # quadrature contributes at most the certified column sum at both ends.
    half = (change.stop-change.start)/2
    middle = (change.stop+change.start)/2
    return min(1.,float(abs(np.sin(half)*np.sin(middle-axis))+residual))


def compile_guarded(left,right,device):
    bound = upper_bound(left,right)
    if bound <= TOLERANCE:
        return None,bound
    choices,_ = compile_release(left,right,device)
    if not choices:
        return None,0.
    return choices['joint'],bound


def run_releases(pairs,device,sample,rng):
    """Return every decision, including comparisons discharged before sampling."""
    active = {}
    results = {}
    for key,(left,right) in pairs.items():
        case,bound = compile_guarded(left,right,device)
        if case is None:
            results[key] = dict(alarm=False,shots=0,alpha=0.,ideal_witness=None,
                                resources=np.zeros(4,dtype=int),ideal_upper=bound)
        else:
            active[key] = case
    results.update(run_suite(active,sample,rng,review=False))
    return {key:results[key] for key in pairs}
