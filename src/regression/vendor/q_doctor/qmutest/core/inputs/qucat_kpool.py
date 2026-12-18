from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit

from ..types import InputCase, InputCaseMetaV1, OracleFn
from .base import InputMutator

from ..oracle.measure import MeasureLibrary
from .mutator.qucat.tc_generator import PICTWrapper


OracleFactory = Callable[[Any], OracleFn]


@dataclass
class QuCATProbeMeta:
    n: int
    k_strength: int
    input_bitstring: str
    oracle_type: str
    note: str = ""


class QuCATKPoolInputMutator(InputMutator):
    """
    QuCAT combinatorial inputs with strength pool scheduling.

    Modes:
      - mode="max":   always use k=min(k_max, n)
      - mode="inc":   start from k_start; for random_balanced, when a full bag is exhausted,
                      advance k until k_max.

    Pools:
      - input pool keyed by (n,k)
      - oracle/measure/observe finalized by base._finalize_case
      - oracle factories may be empty -> oracle_fn=None
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        n_qubits: Optional[int] = None,
        # ----- strength schedule -----
        mode: str = "max",  # "max" | "inc"
        k_max: int = 4,
        k_start: int = 2,
        advance_on: str = "exhaust",
        # ----- PICT -----
        pict_path: Optional[str] = None,
        pict_base_options: Optional[List[str]] = None,
        seeding_file: Optional[Path] = None,
        input_select: str = "random_balanced",
        # ----- oracle factories (nullable) -----
        oracle_factories: Optional[Sequence[OracleFactory]] = None,
        oracle_select: str = "first",
        # ----- measure -----
        measure_lib: Optional[MeasureLibrary] = None,
        # ----- input init behavior -----
        bitstring_reverse: bool = False,
        # ----- observe -----
        shots: int = 4096,
        return_counts: bool = True,
        **kwargs,
    ):
        # NOTE: oracle_factories allowed to be None/[] under your new rule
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

        self.mode = str(mode)
        if self.mode not in ("max", "inc"):
            raise ValueError(f"Unknown mode: {self.mode}")

        self.k_max = int(k_max)
        self.k_start = int(k_start)
        if self.k_start < 1:
            raise ValueError("k_start must be >= 1")
        if self.k_max < self.k_start:
            raise ValueError("k_max must be >= k_start")

        self.advance_on = str(advance_on)
        if self.advance_on not in ("exhaust",):
            raise ValueError(f"Unknown advance_on: {self.advance_on}")

        self.pict = PICTWrapper(pict_path=pict_path)
        self.pict_base_options = list(pict_base_options) if pict_base_options else []
        self.seeding_file = seeding_file

        self.input_select = str(input_select)
        if self.input_select not in ("first", "cycle", "random", "random_balanced"):
            raise ValueError(f"Unknown input_select: {self.input_select}")

        self.bitstring_reverse = bool(bitstring_reverse)

        # ---- strength state (for inc mode) ----
        self._cur_k = self.k_max if self.mode == "max" else self.k_start

        # ---- pools keyed by (n,k) ----
        self._pool_key: Optional[Tuple[int, int]] = None
        self._input_pool: List[str] = []
        self._input_cycle_idx = 0
        self._input_bag: List[int] = []

        if hasattr(self, "config_dict") and isinstance(self.config_dict, dict):
            self.config_dict.update(
                {
                    "mode": self.mode,
                    "k_start": self.k_start,
                    "k_max": self.k_max,
                    "advance_on": self.advance_on,
                    "input_select": self.input_select,
                    "bitstring_reverse": self.bitstring_reverse,
                    "pict_base_options": self.pict_base_options,
                    "seeding_file": (
                        str(self.seeding_file)
                        if self.seeding_file is not None
                        else None
                    ),
                }
            )

    # --------------------------
    # input pool for (n,k)
    # --------------------------
    def _pict_options_for_k(self, k: int) -> List[str]:
        base = [
            opt
            for opt in self.pict_base_options
            if not opt.strip().lower().startswith("/o:")
        ]
        return base + [f"/o:{int(k)}"]

    def _build_pool(self, n: int, k: int) -> List[str]:
        bitstrings = self.pict.generate(
            qubit_nums=n,
            seeding_file=self.seeding_file,
            options=self._pict_options_for_k(k),
        )
        pool: List[str] = []
        for s in bitstrings:
            s = str(s).strip()
            if len(s) != n:
                raise ValueError(f"PICT produced bitstring length {len(s)} != {n}: {s}")
            if any(c not in "01" for c in s):
                raise ValueError(f"PICT produced non-binary bitstring: {s}")
            pool.append(s)
        if not pool:
            raise RuntimeError(f"PICT returned empty test suite for n={n}, k={k}")
        return pool

    def _ensure_pool(self, n: int, k: int) -> None:
        key = (n, k)
        if self._pool_key == key and self._input_pool:
            return
        self._input_pool = self._build_pool(n, k)
        self._pool_key = key
        self._input_cycle_idx = 0
        self._input_bag = []

    def _pick_from_pool(self) -> str:
        pool = self._input_pool
        m = len(pool)
        if m == 1:
            return pool[0]

        if self.input_select == "first":
            return pool[0]

        if self.input_select == "cycle":
            s = pool[self._input_cycle_idx % m]
            self._input_cycle_idx += 1
            return s

        if self.input_select == "random":
            return pool[self.rng.randrange(0, m)]

        if self.input_select == "random_balanced":
            if not self._input_bag:
                self._input_bag = list(range(m))
                self.rng.shuffle(self._input_bag)
            return pool[self._input_bag.pop()]

        raise ValueError(f"Unknown input_select: {self.input_select}")

    def _advance_k_if_needed(self) -> None:
        # Only for mode="inc": when current pool has been exhausted in balanced mode.
        if self.mode != "inc":
            return
        if self._cur_k < self.k_max:
            self._cur_k += 1

    @staticmethod
    def _build_init_circuit(n: int, bitstring: str) -> QuantumCircuit:
        qc = QuantumCircuit(n, name=f"qucat_k_in_{bitstring}")
        if len(bitstring) != n:
            raise ValueError(f"bitstring length {len(bitstring)} != n {n}")
        # Match Statevector.from_label ordering: leftmost bit is qubit n-1.
        for i, b in enumerate(bitstring):
            if b == "1":
                qc.x(n - 1 - i)
            elif b != "0":
                raise ValueError(f"Invalid bit '{b}' in '{bitstring}'")
        return qc

    # --------------------------
    # main entry
    # --------------------------
    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        # decide k
        k_raw = self.k_max if self.mode == "max" else self._cur_k
        k = min(int(k_raw), n)
        self._ensure_pool(n, k)

        bitstring = self._pick_from_pool()

        # in inc + random_balanced: when bag just exhausted, advance k for NEXT call
        if self.mode == "inc" and self.input_select == "random_balanced":
            if len(self._input_bag) == 0:
                self._advance_k_if_needed()

        bit_eval = bitstring[::-1] if self.bitstring_reverse else bitstring
        qc_in = self._build_init_circuit(n, bit_eval)

        payload_obj = QuCATProbeMeta(
            n=n,
            k_strength=int(k),
            input_bitstring=bit_eval,
            oracle_type="external_factory",
            note=f"mode={self.mode}, k={k}, input_select={self.input_select}, reverse={self.bitstring_reverse}",
        )

        meta: InputCaseMetaV1 = {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": qc_in.name,
            "note": payload_obj.note,
            "payload": {
                "k_strength": int(k),
                "input_bitstring": bit_eval,
            },
        }

        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload_obj,
            n=int(n),
            t=int(t),
            meta=meta,
        )

    # --------------------------
    # suite (keep your strategy)
    # --------------------------
    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
        num_cases: int,
    ) -> List[InputCase]:
        num_cases = int(num_cases)
        if num_cases <= 0:
            return []

        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        # helpers
        def build_union_pool(k_lo: int, k_hi: int) -> List[str]:
            pool_all: List[str] = []
            for k in range(int(k_lo), int(k_hi) + 1):
                pool_all.extend(self._build_pool(n, k))
            self.rng.shuffle(pool_all)
            pool_all = list(dict.fromkeys(pool_all))  # stable de-dupe
            if not pool_all:
                raise RuntimeError(f"Empty pool for n={n}, k in [{k_lo},{k_hi}]")
            return pool_all

        def infer_best_k_by_budget(k_lo: int, k_hi: int, budget: int) -> int:
            best_k = int(k_lo)
            for k in range(int(k_lo), int(k_hi) + 1):
                sz = len(self._build_pool(n, k))
                if sz <= budget:
                    best_k = int(k)
            return best_k

        k_lo = max(1, min(int(self.k_start), n))
        k_hi = max(k_lo, min(int(self.k_max), n))

        # choose pool construction policy
        if getattr(self, "infer_k_from_num", False):
            k_star = infer_best_k_by_budget(k_lo, k_hi, num_cases)
            pool = self._build_pool(n, int(k_star))
        else:
            if self.mode == "inc":
                pool = build_union_pool(k_lo, k_hi)
            else:
                pool = self._build_pool(n, int(k_hi))

        # select exact num_cases (uniform without replacement)
        if num_cases >= len(pool):
            chosen = list(pool)
            self.rng.shuffle(chosen)
        else:
            chosen = self.rng.sample(pool, num_cases)

        out: List[InputCase] = []
        for i, bitstring in enumerate(chosen):
            ti = int(t) + i
            bit_eval = bitstring[::-1] if self.bitstring_reverse else bitstring
            qc_in = self._build_init_circuit(n, bit_eval)

            payload_obj = QuCATProbeMeta(
                n=n,
                k_strength=-1,  # suite union, not a single k
                input_bitstring=bit_eval,
                oracle_type="external_factory",
                note="suite",
            )

            meta: InputCaseMetaV1 = {
                "schema_version": 1,
                "generator": type(self).__name__,
                "n": int(n),
                "t": int(ti),
                "probe_name": qc_in.name,
                "note": payload_obj.note,
                "payload": {
                    "input_bitstring": bit_eval,
                    "case_index": int(i),
                },
            }

            out.append(
                self._finalize_case(
                    qc_in=qc_in,
                    payload_obj=payload_obj,
                    n=int(n),
                    t=int(ti),
                    meta=meta,
                )
            )

        return out
