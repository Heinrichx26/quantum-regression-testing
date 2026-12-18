# qmutest/inputs/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from socket import TIPC_MEDIUM_IMPORTANCE
from typing import Optional, Callable, Any, Sequence

from qiskit import QuantumCircuit
import random

from ..types import InputCase, OracleFn, InputCaseMetaV1
from ..oracle.measure import MeasureLibrary, MeasureContext, default_measure_library
from ..observe.spec import ObservationSpec

OracleFactory = Callable[[Any], OracleFn]

class InputMutator(ABC):
    """
    Template-method base:
      - subclass implements probe construction + payload packing
      - base handles measure picking, oracle picking, meta packing, suite generation
    """
    def __init__(
        self,
        *,
        seed: int = 0,
        n_qubits: Optional[int] = None,
        # pools
        measure_lib: Optional[MeasureLibrary] = None,  # None means "disable qc_measure"
        oracle_factories: Optional[Sequence[OracleFactory]] = None,
        oracle_select: str = "first",  # first|cycle|random|random_balanced
        # observe defaults
        shots: int = 4096,
        return_counts: bool = True,
        observe_type: str = "prob_dict",
        observe_mode: str = "shots",
        **kwargs,
    ):
        self.seed = int(seed)
        self.n_qubits = n_qubits

        self.rng = random.Random(self.seed)

        if measure_lib is None:
            self.measure_lib = default_measure_library()
        else:
            self.measure_lib = measure_lib  # keep None semantics: explicit disable
        self.shots = int(shots)
        self.return_counts = bool(return_counts)
        self.observe_type = str(observe_type)
        self.observe_mode = str(observe_mode)

        # oracle pool
        self.oracle_factories = list(oracle_factories) if oracle_factories else []
        self.oracle_select = str(oracle_select)
        self._oracle_cycle_idx = 0
        self._oracle_bag = []

        # generic config snapshot (subclass can extend)
        self.config_dict: dict[str, Any] = {
            "type": type(self).__name__,
            "seed": self.seed,
            "oracle_select": self.oracle_select,
            "shots": self.shots,
            "observe_type": self.observe_type,
            "observe_mode": self.observe_mode,
            "return_counts": self.return_counts,
            "oracle_factories": [getattr(f, "__name__", f.__class__.__name__) for f in self.oracle_factories],
            "measure_lib": None if self.measure_lib is None else type(self.measure_lib).__name__,
        }

    def _build_probe(
        self,
        *,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
    ) -> tuple[QuantumCircuit, Any]:
        """
        Return (qc_in, payload_obj).
        payload_obj can be dataclass/dict/any object used by oracle factory & meta packing.
        """
        ...

    def _finalize_case(self, *, qc_in, payload_obj, n, t, meta) -> InputCase:
        qc_measure = self._pick_measure(n=n, t=t, payload_obj=payload_obj)
        factory = self._pick_oracle_factory()
        oracle_fn = factory(payload_obj) if factory else None
        observe = self._build_observation()
        return InputCase(qc_in=qc_in, qc_measure=qc_measure, observe=observe, oracle_fn=oracle_fn, meta=meta)

    @abstractmethod
    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        """
        Return an InputCase:
          - qc_in: input circuit (state preparation/pre-gates), tester will execute qc_in.compose(U)
          - oracle_fn: compare original/mutant output distributions, output whether it kills
          - meta: arbitrary metadata (w, k, threshold, seed, etc.)
        """
        ...

    def _pick_oracle_factory(self) -> OracleFactory:
        if not self.oracle_factories:
            return None
        n = len(self.oracle_factories)
        if n == 1 or self.oracle_select == "first":
            return self.oracle_factories[0]

        if self.oracle_select == "cycle":
            f = self.oracle_factories[self._oracle_cycle_idx % n]
            self._oracle_cycle_idx += 1
            return f

        if self.oracle_select == "random":
            return self.oracle_factories[self.rng.randrange(0, n)]

        if self.oracle_select == "random_balanced":
            if not self._oracle_bag:
                self._oracle_bag = list(range(n))
                self.rng.shuffle(self._oracle_bag)
            idx = self._oracle_bag.pop()
            return self.oracle_factories[idx]

        raise ValueError(f"Unknown oracle_select: {self.oracle_select}")

    def _pick_measure(
        self, *, n: int, t: int, payload_obj: Any
    ) -> Optional[QuantumCircuit]:
        ctx = MeasureContext(
            n=int(n),
            t=int(t),
            meta=payload_obj,
            rng_seed=self.rng.randrange(1 << 30),
        )
        mpick = self.measure_lib.pick(ctx)
        return mpick.qc_measure

    def _build_observation(self) -> ObservationSpec:
        return ObservationSpec(
            type=self.observe_type,
            options={
                "mode": self.observe_mode,
                "shots": self.shots,
                "return_counts": self.return_counts,
            },
        )

    def _build_inputcase_meta(
        self,
        *,
        n: int,
        t: int,
        qc_in: QuantumCircuit,
        payload_obj: Any,
    ) -> InputCaseMetaV1:
        payload = self._pack_payload(payload_obj)
        return {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": qc_in.name,
            "note": self._note(payload_obj),
            "payload": payload,
        }

    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        *,
        t: int,
        num_cases: int,
    ) -> list[InputCase]:
        """
        Optional hook: subclasses can override to implement custom suite logic.
        Return:
          - None: fallback to default loop(generate)
          - List[InputCase]: use it directly
        """
        m = int(num_cases)
        if m <= 0:
            return []

        custom = self._generate_suite_impl(
            original_circuit, mutant_circuit, t=int(t), num_cases=m
        )
        if custom is not None:
            return custom

        # default: minimal intrusion
        return [self.generate(original_circuit, mutant_circuit, t=int(t)) for _ in range(m)]

    def _generate_suite_impl(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        *,
        t: int,
        num_cases: int,
    ) -> Optional[list[InputCase]]:
        """
        Optional hook: subclasses can override to implement custom suite logic.
        Return:
          - None: fallback to default loop(generate)
          - List[InputCase]: use it directly
        """
        return None
