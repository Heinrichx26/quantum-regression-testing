from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence

from qiskit import QuantumCircuit

from qmutest.core.oracle.measure.library import MeasureLibrary

from ..types import InputCase, InputCaseMetaV1, OracleFn
from .base import InputMutator

OracleFactory = Callable[[Any], OracleFn]


def _int_to_bitstring(x: int, n: int) -> str:
    return format(int(x), f"0{int(n)}b")


def build_basis_input_circuit(n: int, bitstring: str) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"qc_in_{bitstring}")
    if len(bitstring) != n:
        raise ValueError(f"bitstring length {len(bitstring)} != n {n}")
    for j, b in enumerate(bitstring):
        if b == "1":
            qc.x(j)
        elif b != "0":
            raise ValueError(f"Invalid bit '{b}' in '{bitstring}'")
    return qc


def sample_basis_bitstrings(n: int, num: int, rng: random.Random) -> List[str]:
    if n <= 0:
        return []
    N = 1 << n
    num = int(num)
    if num >= N:
        # 返回全集（再打散一下避免顺序 bias）
        xs = list(range(N))
        rng.shuffle(xs)
        return [_int_to_bitstring(i, n) for i in xs]
    # 无放回均匀采样 indices
    idxs = rng.sample(range(N), num)
    return [_int_to_bitstring(i, n) for i in idxs]


class BasisUniformSuiteMutator(InputMutator):
    """
    Quito/QuSBT: uniformly sample inputs from computational basis {0,1}^n.

    Shots-only:
      - qc_measure always None (no extra measure circuit)
      - observe is prob_dict(shots) via base._finalize_case
      - oracle may be None if oracle_factories is empty/None
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        n_qubits: Optional[int] = None,
        oracle_factories: Optional[Sequence[OracleFactory]] = None,  # ✅ allow None/[]
        oracle_select: str = "random_balanced",
        # ----- measure -----
        measure_lib: Optional[MeasureLibrary] = None,
        bitstring_reverse: bool = False,
        shots: int = 4096,
        return_counts: bool = True,
        **kwargs,
    ):
        super().__init__(
            seed=seed,
            n_qubits=n_qubits,
            oracle_factories=oracle_factories,
            oracle_select=oracle_select,
            measure_lib=measure_lib,
            shots=int(shots),
            return_counts=bool(return_counts),
            observe_type="prob_dict",
            **kwargs,
        )
        self.rng: random.Random = getattr(self, "rng", random.Random(self.seed))
        self.bitstring_reverse = bool(bitstring_reverse)

        if hasattr(self, "config_dict") and isinstance(self.config_dict, dict):
            self.config_dict.update(
                {
                    "bitstring_reverse": self.bitstring_reverse,
                }
            )

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        suite = self.generate_suite(
            original_circuit, mutant_circuit, t=int(t), num_cases=1
        )
        return suite[0] if suite else []

    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
        num_cases: int,
    ) -> List[InputCase]:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        m = int(num_cases)
        if m <= 0:
            return []

        bitstrings = sample_basis_bitstrings(n, m, self.rng)

        out: List[InputCase] = []
        for i, bs in enumerate(bitstrings):
            t_i = int(t) + i
            bs_eval = bs[::-1] if self.bitstring_reverse else bs
            qc_in = build_basis_input_circuit(n, bs_eval)

            payload_obj = {"n": int(n), "t": int(t_i), "input_bitstring": bs_eval}

            meta: InputCaseMetaV1 = {
                "schema_version": 1,
                "generator": type(self).__name__,
                "n": int(n),
                "t": int(t_i),
                "probe_name": getattr(qc_in, "name", None),
                "payload": {"input_bitstring": bs_eval},
            }

            out.append(
                self._finalize_case(
                    qc_in=qc_in,
                    payload_obj=payload_obj,
                    n=int(n),
                    t=int(t_i),
                    meta=meta,
                )
            )

        return out
