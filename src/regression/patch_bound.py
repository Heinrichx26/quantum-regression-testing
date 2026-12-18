"""One-sided lower bound on ideal total variation from the midpoint tangent."""
from itertools import combinations
import numpy as np
from qiskit.circuit.library import PhaseGate, U1Gate, CPhaseGate, CU1Gate
from multi_edit import PathProbe
from tangent_score import predict


def parity_derivative(state, subset):
    # Contract <psi|Z_subset|dpsi> using a two-channel center tensor.
    transfer = np.ones((1,1), complex)
    for i, site in enumerate(state.sites):
        bra, ket = site if i == state.center else (site,site)
        sign = np.array([1., -1.]) if state.order[i] in subset else np.ones(2)
        transfer = np.einsum('ij,iak,jal,a->kl', transfer, bra.conj(), ket, sign, optimize=True)
    return 2*float(transfer[0,0].real)


def truncation_bound(path, state):
    # Each orthogonal split discards a two-channel residual. A later gate can
    # propagate an amplitude residual into the tangent with norm <= ||U'||.
    delta = path.stop-path.start
    norm = np.linalg.norm(delta)
    speeds = dict(zip(path.template.parameters, abs(delta)/max(norm,1e-15), strict=True))
    growth = 0.
    for item in path.template:
        op = item.operation
        if op.is_parameterized():
            unit = 1. if isinstance(op,(PhaseGate,U1Gate,CPhaseGate,CU1Gate)) else .5
            growth += unit*speeds[op.params[0]]
    # At most 2*w splits per gate, including center movement and swaps.
    error = np.sqrt(2*path.template.num_qubits*len(path.template)*state.loss)
    return norm * error * (growth + (1+error)*(1+growth))


def certify(path, direction, refine=True, rank=8):
    state, output = direction
    wires = list(output)
    best, location = 0., ()
    for order in (1,2):
        for support in combinations(wires,order):
            value = abs(parity_derivative(state, support))
            if value > best:
                best, location = value, support
    delta = path.stop - path.start
    slope = np.linalg.norm(delta)*best/2
    omega = np.sum(abs(delta))/2
    # For f(t) = [E(Z;t)-E(Z;-t)]/2, |f|<=1 and bandwidth <= omega.
    # Bernstein's inequality bounds the cubic Taylor remainder by omega^3/6.
    truncation = truncation_bound(path,state)
    remainder = omega**3/6
    lower = max(0., slope - remainder - truncation - 1e-9)
    initial = lower
    if refine and not lower and omega > 0:
        # The two-point Gauss rule averages the derivative at +/-1/sqrt(3).
        # Its normalized fourth-order error constant is (1/5-1/9)/4!.
        states = []
        for node in (-1/np.sqrt(3),1/np.sqrt(3)):
            offset = node*delta/2
            local = PathProbe(path.template,path.start+offset,path.stop+offset)
            center, _ = predict(local,rank)
            states.append(center)
        best = 0.
        for order in (1,2):
            for support in combinations(wires,order):
                value = abs(sum(parity_derivative(s,support) for s in states))/2
                if value > best:
                    best, location = value, support
        slope = np.linalg.norm(delta)*best/2
        truncation = sum(truncation_bound(path,s) for s in states)/2
        remainder = omega**5/270
        lower = max(0., slope - remainder - truncation - 1e-9)
    return dict(lower=lower, midpoint=initial, linear=slope, remainder=remainder, truncation=truncation,
                support=','.join(str(output[q]) for q in location))
