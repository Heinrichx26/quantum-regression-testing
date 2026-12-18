from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


@dataclass
class SimConfig:
    use_sampling: bool = False
    shots: int = 4096


def statevector_prob_dict(qc: QuantumCircuit | None) -> Dict[str, float]:
    assert qc, ValueError("qc is None. Check input quantum circuit.")
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    return {k: float(v) for k, v in probs.items()}


def sample_prob_dict(
    prob: Dict[str, float], shots: int, rng: np.random.Generator
) -> Dict[str, float]:
    keys = list(prob.keys())
    p = np.array([prob[k] for k in keys], dtype=float)
    s = float(p.sum())
    if s <= 0:
        return {k: 0.0 for k in keys}
    p = p / s
    counts = rng.multinomial(int(shots), p)
    return {k: float(c) / float(shots) for k, c in zip(keys, counts)}
