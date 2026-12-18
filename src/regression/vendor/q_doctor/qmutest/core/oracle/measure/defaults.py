# qmutest/core/measure/defaults.py
from __future__ import annotations

from .library import MeasureLibrary
from .rotations import (
    measure_comp,
    measure_x,
    measure_y,
    measure_qft_dagger,
    measure_random_local_clifford,
)


def default_rotate_measure_library(
    *, seed: int = 0, qft_do_swaps: bool = False
) -> MeasureLibrary:
    return MeasureLibrary(
        factories=[
            measure_comp(),
            measure_x(),
            measure_y(),
            measure_qft_dagger(do_swaps=qft_do_swaps),
            measure_random_local_clifford(depth=2, entangle_rate=0.2),
        ],
        select="random_balanced",
        seed=seed,
    )


def default_measure_library(
    *, seed: int = 0, qft_do_swaps: bool = False
) -> MeasureLibrary:
    return MeasureLibrary(
        factories=[
            measure_comp(),
        ],
        select="random_balanced",
        seed=seed,
    )
