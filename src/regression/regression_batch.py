"""Run sequential multi-angle regression tests with a caller-supplied sampler."""
from dataclasses import dataclass
import numpy as np
from compact_path import compress, plan
from patch_execution import map_template, ideal
from patch_test import prepare
from readout_network import encode, strength
from suite_budget import information
from suite_controller import SequentialTest, looks
from semantic_review import difference_bound
from factorial_study import allocate
from simulate import hardware


@dataclass
class Comparison:
    left: object
    right: object
    circuit: object
    weights: np.ndarray
    angles: np.ndarray
    signal: np.ndarray
    information: float
    cost: np.ndarray
    base_cost: np.ndarray

    def settings(self, n, rng):
        """Produce both arms with independently randomized counts per setting."""
        for arm in range(2):
            counts = rng.multinomial(n,self.weights)
            for pair,count in zip(self.angles,counts,strict=True):
                if count:
                    yield arm,self.circuit.assign_parameters(pair[arm]),int(count)


def compile_pair(left,right,device,mapped=None):
    """Prepare a compressed terminal-measurement patch on a calibrated backend."""
    raw = plan(left,right)
    test = prepare(left,right)
    if raw is None or not test.direction or test.margin or not test.per_arm:
        raise ValueError('Batch mode requires a nonempty angle path with a direction')
    path = compress(left,right,raw)
    scale,weights,angles = path.settings()
    if not len(path.start) or scale<=0:
        raise ValueError('Empty path after compression')
    if mapped is None:
        mapped = map_template(path.template,device)
    else:
        if [p.name for p in mapped.parameters] != [p.name for p in path.template.parameters]:
            raise ValueError('Cached circuit has different parameter order')
        mapped = mapped.assign_parameters(list(path.template.parameters))
        for point,source in [(path.start,left),(path.stop,right)]:
            if not np.allclose(ideal(mapped.assign_parameters(point)),ideal(source),atol=1e-9,rtol=0):
                raise ValueError('Cached circuit does not implement this comparison')
    cx = mapped.count_ops().get('cx',0)
    ops = sum(n for g,n in mapped.count_ops().items() if g not in ('measure','barrier'))
    base_cost = np.array([1,cx,ops,mapped.num_clbits])
    code = encode(mapped,path,scale,hardware(device)[0].target)
    extra = len(code.nodes)
    cost = np.array([1,cx+extra,ops+extra,code.circuit.num_clbits])
    return Comparison(left,right,code.circuit,weights,angles,code.signal,
                      information(raw,scale,cx),cost,base_cost)


def run_suite(cases, sample, rng, review=True):
    """Sample each requested block as sample(key, arm, bound_circuit, shots).

    The callback returns one integer count per possible classical output.
    The runtime alarm concerns the observed distributions. Source witnesses are
    separately reported for inconclusive tests when ideal review is requested.
    """
    keys = tuple(cases)
    if not keys:
        return {}
    ordered = [cases[k] for k in keys]
    costs = np.stack([item.cost for item in ordered])
    remaining = 1024*np.stack([item.base_cost for item in ordered]).sum(0)
    cuts,extend = allocate(np.array([c.information for c in ordered]),
                           np.array([strength(c.signal) for c in ordered]),True)
    tests = [SequentialTest(c.signal,t) for c,t in zip(ordered,cuts,strict=True)]
    active = list(range(len(keys)))
    last = 0
    for size in looks(len(keys)):
        step = size-last
        if not active:
            break
        charge = step*costs[active].sum(0)
        if (charge>remaining).any():
            break
        open_next = []
        for i in active:
            case = ordered[i]
            hist = np.zeros((2,2**case.circuit.num_clbits),dtype=np.int64)
            for arm,circuit,n in case.settings(step,rng):
                vector = np.asarray(sample(keys[i],arm,circuit,n))
                if (vector.shape!=hist[arm].shape or not np.issubdtype(vector.dtype,np.integer)
                        or (vector<0).any() or vector.max()>n or int(vector.sum())!=n):
                    raise ValueError('Sampler returned invalid output counts')
                hist[arm] += vector.astype(np.int64)
            _,stop = tests[i].observe(*hist)
            if extend[i] and not stop[0]:
                open_next.append(i)
        remaining -= charge
        active = open_next
        last = size
    result = {}
    for i,key in enumerate(keys):
        test = tests[i]
        case = ordered[i]
        alarm = bool(test.hit[0])
        witness = difference_bound(case.left,case.right) if review and not alarm else None
        result[key] = dict(alarm=alarm,shots=2*test.size,alpha=1/cuts[i],ideal_witness=witness,
                           resources=2*test.size*case.cost)
    return result
