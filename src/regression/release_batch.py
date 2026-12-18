"""Compile released software pairs into single-phase or direct batch tests."""
from dataclasses import dataclass
import numpy as np
from patch_test import prepare, intervention
from phase_reflection import reduce_controls, reflect
from simulate import hardware, split, circuits_on_chip, normalize
from pooled_study import nominal
from multi_edit import PathProbe
from readout_network import channel, encode, strength


def charge(circuit):
    counts = circuit.count_ops()
    gates = sum(n for name,n in counts.items() if name not in ('measure','barrier'))
    return np.array([1, counts.get('cx',0), gates, circuit.num_clbits])


@dataclass
class BoundComparison:
    left: object
    right: object
    arms: tuple
    signal: np.ndarray
    base_cost: np.ndarray
    indices: np.ndarray
    scale: float = 1.

    @property
    def circuit(self):
        return self.arms[0]

    @property
    def cost(self):
        return (charge(self.arms[0])+charge(self.arms[1]))/2

    @property
    def information(self):
        return float(strength(self.signal))/2

    def settings(self, n, rng):
        for arm, circuit in enumerate(self.arms):
            yield arm,circuit,n


def direct_signal(arms, target):
    """Use generic gate noise and public symmetric readout, before sampling."""
    forecasts = []
    for circuit in arms:
        body,wires = split(circuit)
        body.save_probabilities(wires)
        result = nominal().run(body,shots=1,seed_simulator=19764).result()
        readout = channel([target['measure'][q,].error for q in wires])
        forecasts.append(normalize(result.data(0)['probabilities'] @ readout))
    a,b = forecasts
    return np.stack([b-a,(a+b)/2])


def compile_release(left, right, device):
    """Return the two-factor comparison, plus the common-layout direct baseline."""
    test = prepare(left,right)
    if not test.per_arm:
        return {}, None
    chip = hardware(device)[0]
    indices = np.arange(2**left.num_clbits)
    if test.route == 'original':
        arms = tuple(circuits_on_chip([left,right],chip))
        base = (charge(arms[0])+charge(arms[1]))/2
        direct = BoundComparison(left,right,arms,direct_signal(arms,chip.target),base,indices)
        return dict.fromkeys(('direct','plain','network','reflected','joint'),direct), None
    _, sweep = intervention(left,right)
    if sweep is None or sweep.occurrences != 1 or len(test.pairs) != 1:
        raise ValueError('One phase per release comparison required')
    template = reduce_controls(test.template)
    symmetry = reflect(template,sweep.start,sweep.stop)
    # Keep phase gates whose only successors are computational measurements.
    mapped, = circuits_on_chip([template],chip)
    if list(mapped.parameters) != list(template.parameters):
        raise ValueError('Release compilation eliminated an intervention')
    base = charge(mapped).astype(float)
    original = tuple(mapped.assign_parameters([t]) for t in (sweep.start,sweep.stop))
    direct = BoundComparison(left,right,original,direct_signal(original,chip.target),base,indices)

    def compile_angles(a, b, scale):
        # For opposite phase settings, the signed difference equals twice
        # the oriented derivative at their midpoint under a single harmonic.
        center = (a+b)/2
        unit = np.sign(b-a)*.5
        path = PathProbe(template,np.array([center-unit]),np.array([center+unit]))
        def design(depth):
            code = encode(mapped,path,.5,chip.target,depth=depth)
            arms = tuple(code.circuit.assign_parameters([t]) for t in (a,b))
            return BoundComparison(left,right,arms,code.signal,base,code.indices,scale)
        return design(0),design(7)

    a,b = test.pairs[0,:,0]
    plain,network = compile_angles(a,b,test.scale)
    reflected,joint = plain,network
    if symmetry is not None:
        reflected,joint = compile_angles(symmetry.left,symmetry.right,symmetry.scale)
    return dict(direct=direct,plain=plain,network=network,reflected=reflected,joint=joint),symmetry
