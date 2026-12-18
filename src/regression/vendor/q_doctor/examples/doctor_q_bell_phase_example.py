from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qmutest.core.inputs import (
    ConcentratedEntangledInputMutator,
    DickeStateInputMutator,
)
from qmutest.core.oracle.hamming_oracles import jsd_hamming_weight
from qmutest.core.oracle.metrics import jsd_from_prob_dicts


def build_bell_analyzer_program() -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell_analyzer")
    qc.h(0)
    qc.cx(0, 1)
    qc.h(1)
    return qc


def build_phase_fault_bell_program() -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell_analyzer_phase_fault")
    qc.h(0)
    qc.cx(0, 1)
    qc.p(math.pi / 4, 1)
    qc.h(1)
    return qc


def jsd_oracle_factory(payload: Any, *, threshold: float = 1e-6):
    def oracle(
        original_probs: Dict[str, float],
        mutant_probs: Dict[str, float],
    ) -> Dict[str, Any]:
        score = max(0.0, jsd_from_prob_dicts(original_probs, mutant_probs))
        return {
            "killed": bool(score > threshold),
            "score": float(score),
            "metric": "jsd",
            "details": {
                "threshold": float(threshold),
                "payload": getattr(payload, "__dict__", None),
            },
        }

    return oracle


def hamming_tail_oracle_factory(payload: Any, *, threshold: float = 1e-6):
    return jsd_hamming_weight(payload, threshold_jsd=threshold)


def compose_case(case, program: QuantumCircuit) -> QuantumCircuit:
    qc = case.qc_in.compose(program)
    if case.qc_measure is not None:
        qc = qc.compose(case.qc_measure)
    return qc


def observe_probabilities(qc: QuantumCircuit) -> Dict[str, float]:
    return {
        str(bitstring): float(prob)
        for bitstring, prob in Statevector.from_instruction(qc).probabilities_dict().items()
    }


def run_template(template_name: str, mutator) -> None:
    original = build_bell_analyzer_program()
    mutant = build_phase_fault_bell_program()
    case = mutator.generate(original, mutant, t=0)

    original_probs = observe_probabilities(compose_case(case, original))
    mutant_probs = observe_probabilities(compose_case(case, mutant))
    oracle_out = case.oracle_fn(original_probs, mutant_probs)

    print(f"\n[{template_name}]")
    print(f"probe: {case.meta['probe_name']}")
    print(f"note: {case.meta.get('note')}")
    print(f"original probabilities: {original_probs}")
    print(f"mutant probabilities:   {mutant_probs}")
    print(f"oracle: {oracle_out}")


def main() -> None:
    # Dicke probes must be paired with the Hamming-weight POVM. The POVM tail is
    # represented here by jsd_hamming_weight, i.e. classical post-processing of
    # the output distribution, so no extra qc_measure basis rotation is passed.
    run_template(
        "Doctor-Q Dicke head + Hamming-weight tail template",
        DickeStateInputMutator(
            seed=7,
            k_strategy="mid",
            oracle_factories=[hamming_tail_oracle_factory],
            return_counts=False,
        ),
    )

    # The concentrated-entanglement template is a separate Doctor-Q input
    # generator and can be paired with the standard probability-distribution JSD
    # oracle.
    run_template(
        "Doctor-Q concentrated-entanglement template",
        ConcentratedEntangledInputMutator(
            seed=7,
            theta_zero_frac=0.0,
            enable_phase=True,
            entangle_mode="mode1",
            controlled_gate="rz",
            entangle_depth=2,
            prefer_active_anchor=True,
            oracle_factories=[jsd_oracle_factory],
            observe_type="prob_dict",
            return_counts=False,
        ),
    )


if __name__ == "__main__":
    main()
