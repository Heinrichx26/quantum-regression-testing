from __future__ import annotations

from .library import MeasureLibrary
from .rotations import (
    measure_comp,
    measure_x,
    measure_y,
    measure_qft_dagger,
    measure_qft,
    measure_iqft,
    measure_h,
    measure_random_local_clifford,
)


def qft_measure_library(*, seed: int = 0, qft_do_swaps: bool = False) -> MeasureLibrary:
    return MeasureLibrary(
        factories=[
            measure_qft_dagger(do_swaps=qft_do_swaps),
        ],
        select="random_balanced",
        seed=seed,
    )


def xyh_measure_library(*, seed: int = 0) -> MeasureLibrary:
    """
    X/Y/H rotation-focused library.
    Note: H basis is included explicitly via measure_h for clarity.
    """
    return MeasureLibrary(
        factories=[
            measure_x(),
            measure_y(),
            measure_h(),
        ],
        select="random_balanced",
        seed=seed,
    )


def qft_iqft_measure_library(
    *, seed: int = 0, qft_do_swaps: bool = False
) -> MeasureLibrary:
    """QFT + IQFT rotation library."""
    return MeasureLibrary(
        factories=[
            measure_qft(do_swaps=qft_do_swaps),
            measure_iqft(do_swaps=qft_do_swaps),
        ],
        select="random_balanced",
        seed=seed,
    )


def y_qft_iqft_measure_library(
    *, seed: int = 0, qft_do_swaps: bool = False
) -> MeasureLibrary:
    """Y + QFT/IQFT rotation library."""
    return MeasureLibrary(
        factories=[
            measure_y(),
            measure_qft(do_swaps=qft_do_swaps),
            measure_iqft(do_swaps=qft_do_swaps),
        ],
        select="random_balanced",
        seed=seed,
    )


def full_basis_measure_library(
    *, seed: int = 0, qft_do_swaps: bool = False
) -> MeasureLibrary:
    """Full coverage over X/Y/H and QFT/IQFT bases."""
    return MeasureLibrary(
        factories=[
            measure_x(),
            measure_y(),
            measure_h(),
            measure_qft(do_swaps=qft_do_swaps),
            measure_iqft(do_swaps=qft_do_swaps),
        ],
        select="random_balanced",
        seed=seed,
    )

