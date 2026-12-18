# qmutest/core/inputs/quratest_qft.py
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, TypeAlias

from qiskit import QuantumCircuit

from ..types import InputCase, InputCaseMetaV1, OracleFn
from .base import InputMutator

from .mutator.quratest.qft import QFTMutator
from .mutator.quratest.uucnot import UCNOTMutator

# Optional: measure library (you said you can pass empty; default none)
from ..oracle.measure import MeasureLibrary


OracleFactory: TypeAlias = Callable[[Any], OracleFn]  # factory(meta)->OracleFn


OracleFactory = Any  # 保持松类型，避免循环依赖


@dataclass
class QuraTestQFTMeta:
    n: int
    with_amplitude_amplification: bool
    seed: int
    note: str = ""


class QuraTestQFTInputMutator(InputMutator):
    """
    Wrap QuArTest's QFTMutator as an InputMutator producing InputCase.

    - qc_in: QFTMutator(...).generate_circuit(QuantumCircuit(n))
    - qc_measure: forced None (pure computational-basis observation)
    - observe / oracle: handled by base._finalize_case (oracle nullable)
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        with_amplitude_amplification: bool = False,
        n_qubits: Optional[int] = None,
        # oracle pool (nullable)
        oracle_factories: Optional[Sequence[OracleFactory]] = None,
        oracle_select: str = "first",
        # observe settings (shots-mode by default)
        measure_lib: Optional[MeasureLibrary] = None,
        shots: int = 4096,
        return_counts: bool = True,
        # diversify circuits
        reseed_per_test: bool = True,
        # legacy switch (keep for compatibility; if you still need statevector, see note below)
        use_sampling: bool = True,
        **kwargs,
    ):
        # IMPORTANT: force no measure transform for this generator
        super().__init__(
            seed=seed,
            n_qubits=n_qubits,
            oracle_factories=oracle_factories,  # ✅ allow None/[]
            oracle_select=oracle_select,
            measure_lib=measure_lib,  # ✅ always None for QuraTestQFT
            shots=int(shots),
            return_counts=bool(return_counts),
            observe_type="prob_dict",
            **kwargs,
        )

        self.with_amplitude_amplification = bool(with_amplitude_amplification)
        self.reseed_per_test = bool(reseed_per_test)

        self.use_sampling = bool(use_sampling)
        if self.use_sampling and int(shots) <= 0:
            raise ValueError(
                f"shots must be positive when use_sampling=True, got {shots}"
            )

        self.rng: random.Random = getattr(self, "rng", random.Random(self.seed))

        if hasattr(self, "config_dict") and isinstance(self.config_dict, dict):
            self.config_dict.update(
                {
                    "with_amplitude_amplification": self.with_amplitude_amplification,
                    "reseed_per_test": self.reseed_per_test,
                    "use_sampling": self.use_sampling,
                }
            )

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        # decide seed to diversify
        test_seed = self.seed + self.rng.randint(0, 10**9)
        mutator_seed = int(test_seed) if self.reseed_per_test else None

        # build input circuit via QFTMutator (in-place)
        qc0 = QuantumCircuit(n, name="quratest_qft_in0")
        qft_mut = QFTMutator(
            with_amplitude_amplification=self.with_amplitude_amplification,
            seed=mutator_seed,
        )
        qc_in = qft_mut.generate_circuit(qc0)

        payload_obj = QuraTestQFTMeta(
            n=n,
            with_amplitude_amplification=self.with_amplitude_amplification,
            seed=int(test_seed),
            note="quratest_qft_wrapper",
        )

        meta: InputCaseMetaV1 = {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": getattr(qc_in, "name", "quratest_qft_in"),
            "note": payload_obj.note,
            "payload": {
                "with_amplitude_amplification": bool(self.with_amplitude_amplification),
                "test_seed": int(test_seed),
                "reseed_per_test": bool(self.reseed_per_test),
            },
        }

        # finalize: qc_measure is None (since measure_lib=None), oracle maybe None, observe from base
        # NOTE: if you must support statevector when use_sampling=False, see note below.
        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload_obj,
            n=int(n),
            t=int(t),
            meta=meta,
        )

    # optional: delete if base has default suite
    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        *,
        t: int,
        num_cases: int,
    ) -> List[InputCase]:
        m = int(num_cases)
        if m <= 0:
            return []
        return [
            self.generate(original_circuit, mutant_circuit, t=int(t) + i)
            for i in range(m)
        ]


@dataclass
class QuraTestUCNOTMeta:
    n: int
    max_depth: int
    seed: int
    note: str = ""


class QuraTestUCNOTInputMutator(InputMutator):
    """
    Wrapper for QuArTest's UCNOTMutator.

    - qc_in: UCNOTMutator.generate_circuit(num_qubits=n, max_depth=...)
    - qc_measure / oracle_fn / observe: finalized by base._finalize_case
      (oracle factories may be empty -> oracle_fn=None)
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        max_depth: int = 20,
        n_qubits: Optional[int] = None,
        # pools (hand over to base)
        oracle_factories: Optional[Sequence[OracleFactory]] = None,  # ✅ allow None/[]
        oracle_select: str = "first",
        measure_lib: Optional[MeasureLibrary] = None,
        # observation
        shots: int = 4096,
        return_counts: bool = True,
        # (legacy flag) if you still need to support "statevector mode",
        # keep it, but note: base._finalize_case currently assumes shots-mode observation.
        use_sampling: bool = True,
        **kwargs,
    ):
        # 如果你父类已经“统一只用 shots prob_dict”，那就直接固定 observe_type="prob_dict"
        # 并让 use_sampling 仅用于兼容旧配置（或者你也可以直接删掉它）。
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

        self.max_depth = int(max_depth)
        if self.max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {self.max_depth}")

        self.use_sampling = bool(use_sampling)
        if self.use_sampling and int(shots) <= 0:
            raise ValueError(f"shots must be positive when use_sampling=True, got {shots}")

        # base 里应该已经有 self.rng；这里保留只是为了生成 meta seed（最小侵入）
        self.rng: random.Random = getattr(self, "rng", random.Random(self.seed))

        # extend config snapshot (optional)
        if hasattr(self, "config_dict") and isinstance(self.config_dict, dict):
            self.config_dict.update(
                {
                    "max_depth": self.max_depth,
                    "use_sampling": self.use_sampling,
                }
            )

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        # 1) build qc_in (QuArTest wrapper)
        qc_in, _unused = UCNOTMutator.generate_circuit(num_qubits=n, max_depth=self.max_depth)

        # 2) payload/meta object (passed into oracle factory + measure ctx)
        payload_obj = QuraTestUCNOTMeta(
            n=n,
            max_depth=self.max_depth,
            seed=self.seed + self.rng.randint(0, 10**9),
            note="quratest_ucnot_wrapper",
        )

        # 3) meta (keep local packing)
        meta: InputCaseMetaV1 = {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": getattr(qc_in, "name", None),
            "note": payload_obj.note,
            "payload": {
                "max_depth": int(self.max_depth),
            },
        }

        # 4) finalize: base handles measure pick + oracle pick (nullable) + observe
        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload_obj,
            n=int(n),
            t=int(t),
            meta=meta,
        )
