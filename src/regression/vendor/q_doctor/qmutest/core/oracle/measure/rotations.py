# qmutest/core/measure/rotations.py
from __future__ import annotations

import random
from typing import Optional

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT

from .types import MeasureContext, MeasureFactory


def measure_comp(name: str = "measure_comp") -> MeasureFactory:
    """No basis change."""

    def _f(ctx: MeasureContext) -> Optional[QuantumCircuit]:
        return None

    _f.__name__ = name
    return _f


def measure_x(name: str = "measure_x") -> MeasureFactory:
    """Measure in X basis: append H on all qubits."""

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        qc = QuantumCircuit(ctx.n, name=name)
        for q in range(ctx.n):
            qc.h(q)
        return qc

    _f.__name__ = name
    return _f


def measure_h(name: str = "measure_h") -> MeasureFactory:
    """
    Measure in H basis: append H on all qubits.
    (Kept as a distinct factory for explicit H-basis coverage.)
    """

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        qc = QuantumCircuit(ctx.n, name=name)
        for q in range(ctx.n):
            qc.h(q)
        return qc

    _f.__name__ = name
    return _f


def measure_y(name: str = "measure_y") -> MeasureFactory:
    """Measure in Y basis: append Sdg then H on all qubits."""

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        qc = QuantumCircuit(ctx.n, name=name)
        for q in range(ctx.n):
            qc.sdg(q)
            qc.h(q)
        return qc

    _f.__name__ = name
    return _f


def measure_qft_dagger(
    *, do_swaps: bool = False, name: str = "measure_qft_dagger"
) -> MeasureFactory:
    """Measure in QFT basis: append QFT†."""

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        return QFT(num_qubits=ctx.n, do_swaps=do_swaps, name=name).inverse()

    _f.__name__ = name
    return _f


def measure_iqft(
    *, do_swaps: bool = False, name: str = "measure_iqft"
) -> MeasureFactory:
    """Measure in IQFT basis: append IQFT (QFT†)."""

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        return QFT(num_qubits=ctx.n, do_swaps=do_swaps, name=name).inverse()

    _f.__name__ = name
    return _f


def measure_qft(*, do_swaps: bool = False, name: str = "measure_qft") -> MeasureFactory:
    """(Optional) append QFT."""

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        return QFT(num_qubits=ctx.n, do_swaps=do_swaps, name=name)

    _f.__name__ = name
    return _f


def measure_random_local_clifford(
    *,
    depth: int = 2,
    entangle_rate: float = 0.0,
    name: str = "measure_rand_cliff",
) -> MeasureFactory:
    """
    Cheap black-box rotation: shallow random local Cliffords (+ optional light entanglement).
    """
    choices = ["I", "H", "S", "HS", "SH", "HSH"]

    def _f(ctx: MeasureContext) -> QuantumCircuit:
        rng = random.Random(ctx.rng_seed)
        qc = QuantumCircuit(ctx.n, name=f"{name}_d{depth}")
        d = max(1, int(depth))
        for _ in range(d):
            for q in range(ctx.n):
                g = rng.choice(choices)
                if g == "I":
                    pass
                elif g == "H":
                    qc.h(q)
                elif g == "S":
                    qc.s(q)
                elif g == "HS":
                    qc.h(q)
                    qc.s(q)
                elif g == "SH":
                    qc.s(q)
                    qc.h(q)
                elif g == "HSH":
                    qc.h(q)
                    qc.s(q)
                    qc.h(q)
            if entangle_rate > 0 and ctx.n >= 2:
                m = max(1, int(entangle_rate * ctx.n))
                for _ in range(m):
                    a, b = rng.sample(range(ctx.n), 2)
                    qc.cx(a, b)
        return qc

    _f.__name__ = name
    return _f
