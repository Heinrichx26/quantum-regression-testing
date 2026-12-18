# qmutest/core/measure/types.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from qiskit import QuantumCircuit


@dataclass(frozen=True)
class MeasureContext:
    """
    Passed to measure factories to build qc_measure.
    meta can be dict or a dataclass (e.g., QFTProbeMeta).
    """

    n: int
    t: int
    meta: Any
    rng_seed: int


MeasureFactory = Callable[[MeasureContext], Optional[QuantumCircuit]]


@dataclass(frozen=True)
class MeasurePick:
    name: str
    qc_measure: Optional[QuantumCircuit]
