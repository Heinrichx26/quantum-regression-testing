from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, MutableMapping, Tuple, Callable
import os

from tqdm import tqdm
from qiskit import QuantumCircuit, transpile

import time
from collections import defaultdict

from ..observe.spec import ObservationSpec

try:
    from qiskit_aer import AerSimulator
except Exception:  # pragma: no cover
    AerSimulator = None  # type: ignore


DEFAULT_PIPELINE_BUFFER_SIZE = 2
AER_PIPELINE_BUFFER_SIZE = max(
    1,
    int(
        os.environ.get(
            "QUMUTEST_AER_PIPELINE_BUFFER_SIZE",
            str(DEFAULT_PIPELINE_BUFFER_SIZE),
        )
    ),
)

DEFAULT_UNSUPPORTED_DECOMPOSE_NAMES = tuple(
    name.strip()
    for name in os.environ.get("QUMUTEST_AER_DECOMPOSE_UNSUPPORTED", "rccx,ch").split(",")
    if name.strip()
)


@dataclass
class AerRunConfig:
    run_option: Dict[str, Any]
    batch_size: int = 32
    job_timeout_seconds: int = 300
    optimization_level: int = 0
    seed_simulator: Optional[int] = None
    seed_transpiler: Optional[int] = None
    pipeline_buffer_size: int = AER_PIPELINE_BUFFER_SIZE


class AerBatchRunner:
    """
    Aer runner returning observations per circuit.

    Supports:
      - prob_dict (mode=statevector): save_probabilities_dict + shots=0
      - prob_dict (mode=shots): measure_all + counts -> normalized prob_dict

    Submission policy:
      - Each run_observations(...) call is submitted to Aer as a single job.
      - Higher-level testers are responsible for bundling circuits before
        reaching this runner.
    """

    def __init__(self, cfg: AerRunConfig):
        if AerSimulator is None:
            raise RuntimeError("qiskit-aer not available. Please install qiskit-aer.")

        self.cfg = cfg
        self.backend = AerSimulator()
        self._prof = defaultdict(float)
        self._prof_n = defaultdict(int)
        # best-effort apply options (robust to Aer version differences)
        for k, v in (cfg.run_option or {}).items():
            try:
                self.backend.set_options(**{k: v})
            except Exception:
                pass

        if cfg.seed_simulator is not None:
            try:
                self.backend.set_options(seed_simulator=int(cfg.seed_simulator))
            except Exception:
                pass

        self._unsupported_decompose_names = set(DEFAULT_UNSUPPORTED_DECOMPOSE_NAMES)

    def effective_options(self) -> Dict[str, Any]:
        try:
            opts = getattr(self.backend, "options", None)
            if opts is None:
                return {}
            if hasattr(opts, "__dict__"):
                return dict(opts.__dict__)
            return dict(opts)
        except Exception:
            return {}

    @staticmethod
    def _attach_save_probs(qc: QuantumCircuit, label: str = "probs") -> QuantumCircuit:
        qc2 = qc.copy()
        qc2.save_probabilities_dict(qc2.qubits, label=label)  # type: ignore
        return qc2

    @staticmethod
    def _ensure_measure_all(qc: QuantumCircuit) -> QuantumCircuit:
        """
        Ensure circuit has classical bits and final measurements on all qubits.
        We measure all qubits to keep output comparable to statevector prob_dict
        (which is also over all qubits).
        """
        qc2 = qc.copy()

        n = qc2.num_qubits
        if qc2.num_clbits < n:
            from qiskit.circuit import ClassicalRegister

            qc2.add_register(ClassicalRegister(n - qc2.num_clbits))

        # Append measurements at end (doesn't remove existing ones)
        qc2.measure(range(n), range(n))
        return qc2

    def _contains_unsupported_instruction(self, qc: QuantumCircuit) -> bool:
        if not self._unsupported_decompose_names:
            return False
        try:
            return any(
                getattr(inst.operation, "name", None) in self._unsupported_decompose_names
                for inst in qc.data
            )
        except Exception:
            return False

    def _normalize_unsupported_instructions(
        self, circuits: Sequence[QuantumCircuit]
    ) -> List[QuantumCircuit]:
        if not self._unsupported_decompose_names:
            return list(circuits)

        normalized: List[QuantumCircuit] = []
        t0 = time.perf_counter()
        changed = 0
        for qc in circuits:
            cur = qc
            if self._contains_unsupported_instruction(cur):
                changed += 1
                for _ in range(4):
                    if not self._contains_unsupported_instruction(cur):
                        break
                    try:
                        cur = cur.decompose(reps=1)
                    except TypeError:
                        cur = cur.decompose()
                if self._contains_unsupported_instruction(cur):
                    cur = transpile(
                        cur,
                        basis_gates=["id", "rz", "sx", "x", "cx"],
                        optimization_level=0,
                    )
            normalized.append(cur)
        if changed:
            self._prof["normalize_unsupported"] += time.perf_counter() - t0
            self._prof_n["normalize_unsupported"] += changed
        return normalized

    def run_prob_dicts_statevector(
        self, circuits: Sequence[QuantumCircuit]
    ) -> List[Dict[str, float]]:
        if not circuits:
            return []

        t0 = time.perf_counter()
        tc = [self._attach_save_probs(q) for q in circuits]
        self._prof["attach_save_probs"] += time.perf_counter() - t0
        self._prof_n["attach_save_probs"] += len(tc)

        tc = self._normalize_unsupported_instructions(tc)

        t0 = time.perf_counter()
        job = self.backend.run(tc, shots=0)
        self._prof["backend_run_submit"] += time.perf_counter() - t0
        self._prof_n["backend_run_submit"] += len(tc)

        t_wait = time.perf_counter()
        res = job.result(timeout=int(self.cfg.job_timeout_seconds))
        self._prof["job_result_wait"] += time.perf_counter() - t_wait
        self._prof_n["job_result_wait"] += len(tc)

        out: List[Dict[str, float]] = []
        t_parse = time.perf_counter()
        for i in range(len(tc)):
            data = res.data(i)
            probs = data.get("probs", None)
            out.append({str(k): float(v) for k, v in (probs or {}).items()})
        self._prof["parse_probs"] += time.perf_counter() - t_parse
        self._prof_n["parse_probs"] += len(tc)

        return out

    def run_prob_dicts_shots(
        self, circuits: Sequence[QuantumCircuit], *, shots: int, return_counts: bool = False
    ) -> List[Any]:
        if not circuits:
            return []

        S = int(shots)
        if S <= 0:
            raise ValueError(f"shots must be positive for shots mode, got {shots}")

        t0 = time.perf_counter()
        tc = [self._ensure_measure_all(q) for q in circuits]
        self._prof["ensure_measure_all"] += time.perf_counter() - t0
        self._prof_n["ensure_measure_all"] += len(tc)

        tc = self._normalize_unsupported_instructions(tc)

        t0 = time.perf_counter()
        job = self.backend.run(tc, shots=S)
        self._prof["backend_run_submit"] += time.perf_counter() - t0
        self._prof_n["backend_run_submit"] += len(tc)

        t_wait = time.perf_counter()
        res = job.result(timeout=int(self.cfg.job_timeout_seconds))
        self._prof["job_result_wait"] += time.perf_counter() - t_wait
        self._prof_n["job_result_wait"] += len(tc)

        out: List[Any] = []
        t_parse = time.perf_counter()
        for i in range(len(tc)):
            counts = res.get_counts(i) or {}  # Dict[str, int]
            counts = {str(k): int(v) for k, v in counts.items()}
            tot = sum(counts.values()) if counts else 0

            if tot <= 0:
                if return_counts:
                    out.append(
                        {"mode": "shots", "shots": 0, "counts": {}, "prob": {}}
                    )
                else:
                    out.append({})
                continue

            prob = {k: float(v) / float(tot) for k, v in counts.items()}

            if return_counts:
                out.append(
                    {"mode": "shots", "shots": int(tot), "counts": counts, "prob": prob}
                )
            else:
                out.append(prob)
        self._prof["parse_counts"] += time.perf_counter() - t_parse
        self._prof_n["parse_counts"] += len(tc)

        return out

    # def run_prob_dicts_shots(
    #     self, circuits: Sequence[QuantumCircuit], *, shots: int, return_counts: bool = False
    # ) -> List[Any]:
    #     if not circuits:
    #         return []

    #     S = int(shots)
    #     if S <= 0:
    #         raise ValueError(f"shots must be positive for shots mode, got {shots}")

    #     out: List[Any] = []
    #     bs = max(int(self.cfg.batch_size), 1)

    #     for start in range(0, len(circuits), bs):
    #         chunk = circuits[start : start + bs]
    #         # tc = chunk2 = [self._ensure_measure_all(q) for q in chunk]
    #         chunk2 = [self._ensure_measure_all(q) for q in chunk]
    #         tc = [q.decompose(reps=6) for q in chunk2]

    #         job = self.backend.run(tc, shots=S)
    #         res = job.result(timeout=int(self.cfg.job_timeout_seconds))

    #         for i in range(len(tc)):
    #             counts = res.get_counts(i) or {}  # Dict[str, int]
    #             counts = {str(k): int(v) for k, v in counts.items()}
    #             tot = sum(counts.values()) if counts else 0

    #             if tot <= 0:
    #                 if return_counts:
    #                     out.append(
    #                         {"mode": "shots", "shots": 0, "counts": {}, "prob": {}}
    #                     )
    #                 else:
    #                     out.append({})
    #                 continue

    #             prob = {k: float(v) / float(tot) for k, v in counts.items()}

    #             if return_counts:
    #                 out.append(
    #                     {"mode": "shots", "shots": int(tot), "counts": counts, "prob": prob}
    #                 )
    #             else:
    #                 out.append(prob)

    #     return out

    def run_observations(
        self, circuits: Sequence[QuantumCircuit], observe: ObservationSpec
    ) -> List[Any]:
        """
        Unified observation runner.

        observe.type == "prob_dict"
          options.mode: "statevector" (default) | "shots"
          options.shots: int (required if mode=="shots")
        """
        if observe.type == "prob_dict":
            opts = observe.options or {}
            mode = str(opts.get("mode", "statevector")).lower()

            if mode == "statevector":
                return self.run_prob_dicts_statevector(circuits)

            if mode == "shots":
                shots = int(opts.get("shots", 4096))
                return_counts = bool(opts.get("return_counts", False))
                return self.run_prob_dicts_shots(circuits, shots=shots, return_counts=return_counts)

            raise ValueError(f"Unknown prob_dict mode: {mode}")

        raise NotImplementedError(
            f"Observation type '{observe.type}' is not implemented yet. "
            f"Implement it in AerBatchRunner.run_observations()."
        )
