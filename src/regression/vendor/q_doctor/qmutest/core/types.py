from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypedDict, Literal

from qiskit import QuantumCircuit

from .observe.spec import ObservationSpec


# Oracle unified signature:
# returns a dict like:
# {
#   "killed": bool,
#   "score": float,
#   "metric": str,
#   "details": {...}
# }
OracleFn = Callable[[dict[str, float], dict[str, float]], dict[str, Any]]


class InputCaseMetaV1(TypedDict, total=False):
    schema_version: Literal[1]

    # ---- identity / provenance ----
    generator: str  # 哪个 InputCaseGenerator
    n: int  # qubit 数
    t: int  # iteration / round / family index（统一语义）

    # ---- human-readable ----
    probe_name: Optional[str]
    note: Optional[str]

    # ---- generator-specific semantic tags ----
    payload: dict[str, Any]


@dataclass
class InputCase:
    # preparation circuit (what you previously called qc_in)
    qc_in: QuantumCircuit

    # optional measurement-basis / post-unitary circuit appended AFTER program U
    # e.g., qc_measure = QFT(n).inverse() to measure in QFT basis
    qc_measure: Optional[QuantumCircuit] = None

    # observation spec (default: probability dict in computational basis)
    observe: ObservationSpec = field(default_factory=ObservationSpec.prob_dict)

    # oracle consuming observations (currently still prob_dict -> prob_dict)
    oracle_fn: OracleFn = None  # type: ignore[assignment]

    # metadata for logging / debugging / analysis
    meta: InputCaseMetaV1 = field(default_factory=dict)


@dataclass
class MutantResult:
    mutant_name: str
    killed: bool
    first_kill_at: None | int = None
    details: dict[str, Any] | None = None


@dataclass
class ExperimentResult:
    experiment_id: str
    original_file: str
    status: str  # completed | failed | skipped | error
    error: None | str = None
    original_circuit_info: None | dict[str, Any] = None
    mutant_info: None | dict[str, Any] = None
    test_stats: None | dict[str, Any] = None
    results: None | dict[str, Any] = None
