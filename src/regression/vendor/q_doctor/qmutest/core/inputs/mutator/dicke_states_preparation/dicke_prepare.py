from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate


def _gate_i(n: int):
    """2-qubit gate (i): cRy sandwiched by CNOTs. Requires n>=1."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    qc = QuantumCircuit(2, name="(i)")
    qc.cx(0, 1)

    theta = 2 * np.arccos(np.sqrt(1.0 / float(n)))
    cry = RYGate(theta).control(ctrl_state="1")
    qc.append(cry, [1, 0])

    qc.cx(0, 1)
    return qc.to_gate()


def _gate_ii_l(l: int, n: int):
    """3-qubit gate (ii)_l: ccRy sandwiched by CNOTs. Requires 0<=l<=n."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if l < 0 or l > n:
        raise ValueError(f"l must satisfy 0<=l<=n, got l={l}, n={n}")

    qc = QuantumCircuit(3, name=f"(ii)_{l}")
    qc.cx(0, 2)

    # When l==0, theta = 2*arccos(0) = pi; still well-defined.
    # But in our usage below, l starts from 2 for non-trivial blocks.
    theta = 2 * np.arccos(np.sqrt(float(l) / float(n)))
    ccry = RYGate(theta).control(num_ctrl_qubits=2, ctrl_state="11")
    qc.append(ccry, [2, 1, 0])

    qc.cx(0, 2)
    return qc.to_gate()


def _gate_scs_nk(n: int, k: int):
    """
    SCS_{n,k} gate (Definition 3 in the notebook).

    IMPORTANT boundary semantics:
      - Gate width is (k+1) qubits, independent of 'n'.
      - For k==0, SCS_{n,0} is identity on 1 qubit (empty product => identity).
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")

    if k == 0:
        qc = QuantumCircuit(1)
        g = qc.to_gate()
        g.name = f"SCS_{{{n},{k}}}"
        return g

    qc = QuantumCircuit(k + 1, name=f"SCS_{{{n},{k}}}")

    # requires k>=1, width >=2 here
    qc.append(_gate_i(n), [k - 1, k])

    for l in range(2, k + 1):
        qc.append(_gate_ii_l(l, n), [k - l, k - l + 1, k])

    g = qc.to_gate()
    g.name = f"SCS_{{{n},{k}}}"
    return g


def _first_block(n: int, k: int, l: int):
    """
    First block in Lemma 2 product (as in your notebook).
    Acts on n qubits (full register), with an embedded SCS gate of width (k+1).
    """
    if not (0 <= k <= n):
        raise ValueError(f"k must satisfy 0<=k<=n, got n={n}, k={k}")
    if not (k + 1 <= l <= n):
        raise ValueError(f"l must satisfy k+1 <= l <= n, got l={l}, n={n}, k={k}")

    qc = QuantumCircuit(n)

    n_first = l - k - 1
    n_last = n - l

    idxs_scs = list(range(n))

    if n_first != 0:
        idxs_scs = idxs_scs[n_first:]
        # identities on first part (no-op, but keeps intent)
        qc.id(range(n_first))  # optional

    if n_last != 0:
        idxs_scs = idxs_scs[:-n_last]
        qc.append(
            _gate_scs_nk(l, k), idxs_scs
        )  # NOTE: SCS uses 'l' as its 'n' parameter here
        qc.id(list(range(n - n_last, n)))  # optional
    else:
        qc.append(_gate_scs_nk(l, k), idxs_scs)

    g = qc.to_gate()
    g.name = f"first_block(n={n},k={k},l={l})"
    return g


def _second_block(n: int, k: int, l: int):
    """
    Second block in Lemma 2 product.
    """
    if not (0 <= k <= n):
        raise ValueError(f"k must satisfy 0<=k<=n, got n={n}, k={k}")
    if not (2 <= l <= k):
        raise ValueError(f"l must satisfy 2 <= l <= k, got l={l}, k={k}")

    qc = QuantumCircuit(n)

    n_last = n - l
    idxs_scs = list(range(n))

    if n_last != 0:
        idxs_scs = idxs_scs[:-n_last]
        qc.append(_gate_scs_nk(l, l - 1), idxs_scs)  # l>=2 => l-1>=1 safe
        # identities on second part (no-op, but keeps intent)
    else:
        qc.append(_gate_scs_nk(l, l - 1), idxs_scs)

    g = qc.to_gate()
    g.name = f"second_block(n={n},k={k},l={l})"
    return g


def apply_dicke_unitary_U(qc: QuantumCircuit, qubits, k: int, *, barrier: bool = False):
    """
    Apply the 'U_{n,k}' (not gate object; directly appends blocks),
    matching the notebook's Lemma-2 construction.

    Boundary semantics:
      - k==0 => identity (do nothing).
      - Caller is responsible for preparing unary/padding input |0^{n-ℓ}1^ℓ>.
    """
    n = len(qubits)
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0<=k<=n, got n={n}, k={k}")

    if k == 0:
        return qc  # identity

    # first term in Lemma 2: l = k+1..n (reverse)
    for l in range(k + 1, n + 1)[::-1]:
        qc.append(_first_block(n, k, l), qubits)
        if barrier:
            qc.barrier(*qubits)

    # second term in Lemma 2: l = 2..k (reverse)
    for l in range(2, k + 1)[::-1]:
        qc.append(_second_block(n, k, l), qubits)
        if barrier:
            qc.barrier(*qubits)

    return qc


def prepare_dicke_state(n: int, k: int, *, barrier: bool = False) -> QuantumCircuit:
    """
    Prepare |D_n^k> on |0^n>.

    Engineering boundaries:
      - k==0 => returns empty circuit (state remains |0^n>).
      - Fixes Python slicing pitfall (-0) by guarding k>0 explicitly.
    """
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0<=k<=n, got n={n}, k={k}")

    qc = QuantumCircuit(n)

    # unary/padding input |0^{n-k}1^k>
    # 初始态制备，按照论文应该是padding，现在的实现是pad后k位，和原版一样
    if k > 0:
        qc.x(list(range(n - k, n)))  # explicit indices; avoids qr[-0:] pitfall

    if barrier:
        qc.barrier()

    # apply U_{n,k} to map unary -> Dicke
    apply_dicke_unitary_U(qc, list(range(n)), k, barrier=barrier)
    return qc
