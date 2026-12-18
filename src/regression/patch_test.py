"""Plan a regression test from two bound circuits and decide from measured counts."""
from dataclasses import dataclass
import numpy as np
from qiskit.exceptions import QiskitError
from blind_route import terminal
from detect_edit import detect
from local_phase import local_phase
from phase_support import controlled_phase
from compact_path import compress, plan
from scipy.stats import binom
from sparse_shift import allocate
from projection_test import tests, standardize, reject as rank_reject
from conditional_test import permutations
from readout_score import forecast
from tangent_score import predict
from multi_edit import PathProbe
from partial_score import marginal
from specialize import specialize
from release_pairs import no_zeros


def conditional(left, right, direction, rng, alpha):
    if direction is not None:
        return tests(left, right, direction, rng, alpha=alpha)
    pooled = left + right
    active = np.flatnonzero(pooled.sum(axis=0))
    size = int(left[0].sum())
    stat = np.zeros((100, len(left)))
    for i, delta in zip(active, permutations(pooled[:, active], size, rng, 99), strict=True):
        diff = np.vstack([right[:, i] - left[:, i], delta])
        stat += diff**2 / np.maximum(1, pooled[:, i])
    rate = float(rank_reject(stat, alpha).mean())
    return dict(pearson=rate, combined=rate)


def prior_decision(left, right, prior, rng, alpha):
    keys = np.flatnonzero(left+right)
    pooled = left[keys]+right[keys]
    n = int(left.sum())
    labels = np.ones((100, 2*n))
    labels[:, :n] = -1.
    labels[1:] = rng.permuted(labels[1:], axis=1)
    words = np.concatenate([np.repeat(keys, counts[keys]) for counts in (left, right)])
    delta = np.add.reduceat(labels[:, np.argsort(words)], np.cumsum(pooled)-pooled, axis=1)
    pearson = ((delta**2)/pooled).sum(axis=1)
    score = np.maximum(standardize(delta @ prior[keys]), standardize(pearson) - 1.25)
    return bool(rank_reject(score, alpha))


@dataclass
class Experiment:
    route: str
    template: object
    weights: np.ndarray
    pairs: np.ndarray
    scale: float
    per_arm: int
    margin: float = 0.
    direction: object = None
    prior: dict | None = None

    def circuits(self):
        """Draw the setting independently for each arm and shot using these masses."""
        if self.route == 'original':
            yield 1., *self.template
            return
        for weight, (a,b) in zip(self.weights,self.pairs,strict=True):
            yield weight, self.template.assign_parameters(a), self.template.assign_parameters(b)

    def reject(self,left,right,rng,alpha=.05):
        """One decision for one pair of count vectors, pooled over setting identities."""
        if not 0 < alpha < 1:
            raise ValueError('Choose a significance level between zero and one')
        if not self.per_arm:
            return False
        a,b = np.asarray(left),np.asarray(right)
        if a.shape!=b.shape or a.ndim!=1 or not len(a):
            raise ValueError('Both counts must use the same ordered output alphabet')
        for counts in (a,b):
            if (not np.issubdtype(counts.dtype,np.integer) or counts.min()<0
                    or int(counts.sum())!=self.per_arm):
                raise ValueError('Expected one nonnegative integer count per outcome at the planned budget')
        a,b=a.astype(np.int64),b.astype(np.int64)
        circuit = self.template[0] if self.route=='original' else self.template
        if len(a) != 2**circuit.num_clbits:
            raise ValueError('Count alphabet does not match circuit outputs')
        if self.prior is not None:
            return prior_decision(a,b,self.prior['prior'],rng,alpha)
        if self.margin:
            state, mapping = self.direction
            keys = np.flatnonzero(a+b)
            selected = keys[state.score(keys, mapping) > 1e-12]
            hits = self.per_arm + (b[selected] - a[selected]).sum()
            mean = self.per_arm * (1 + self.margin)
            return bool(hits-1 >= mean and binom.sf(hits-1, 2*self.per_arm, (1+self.margin)/2) <= alpha)
        return bool(conditional(a[None], b[None], self.direction, rng, alpha)['combined'])


def intervention(left,right):
    result = detect(left,right) or detect(no_zeros(left),no_zeros(right))
    if result is not None:
        return 'rotation',result
    try:
        phase=local_phase(left,right)
    except QiskitError:
        phase=None
    if phase is not None:
        return 'local_phase',phase
    return 'mixed_phase',controlled_phase(left,right)


def tangent(path):
    # Some controlled gates expose symbolic parameters only on their base gate.
    try:
        for item in path.template:
            gate=item.operation
            if not gate.is_parameterized() and any(getattr(p,'parameters',()) for p in gate.params):
                return marginal(path)
        return predict(path) or marginal(path)
    except (QiskitError,np.linalg.LinAlgError):
        return None


def prepare(left,right,charge=0,cap=1024):
    """Use source structure and a configuration cost stated in shot equivalents."""
    if not isinstance(charge,int) or charge<0 or not isinstance(cap,int) or cap<1:
        raise ValueError('Use an integer setting cost and a positive per-arm budget')
    direct=Experiment('original',(left,right),np.ones(1),np.empty((0,2)),1.,cap)
    if not all(terminal(q) for q in (left,right)):
        return direct
    raw=plan(left,right)
    if raw is None or len(raw.start)==1:
        route,single=intervention(left,right)
        if single is None:
            return direct
        scale,terms=single.settings()
        n=cap-(len(terms)-1)*charge
        if n<=0 or not 0<scale<np.sqrt(n/cap):
            return direct
        circuit=specialize(single.circuit)
        if not circuit.num_parameters:
            return Experiment('equal',circuit,np.empty(0),np.empty((0,2)),0.,0)
        weights,a,b=np.array(terms).T
        direction=None
        if single.occurrences==1:
            direction=tangent(PathProbe(circuit,np.array([single.start]),np.array([single.stop])))
        return Experiment(route,circuit,weights,np.stack([a,b],axis=1)[:,:,None],scale,n,direction=direction)
    try:
        path=compress(left,right,raw)
        direction=tangent(raw)
    except (QiskitError,np.linalg.LinAlgError):
        return direct
    schedule=allocate(path,charge,cap)
    if schedule.kind=='sparse' and direction is None:
        return direct
    prior=None
    if direction is not None and 8<=left.num_qubits<=16 and schedule.kind not in ('equal','sparse'):
        prior=forecast(raw)
    return Experiment(schedule.kind,path.template,schedule.weights,schedule.pairs,schedule.scale,
                      schedule.n,schedule.bias,direction,prior)
