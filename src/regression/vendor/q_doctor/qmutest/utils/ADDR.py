from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _benchmark_root() -> str:
    return str(Path(os.environ.get("BENCHMARK_ROOT", "benchmarks")).expanduser())


@dataclass(frozen=True)
class BenchmarkPaths:
    BENCHMARK_ROOT: str = _benchmark_root()
    BENCHMARK_FILE: str = BENCHMARK_ROOT

    BENCH_LOW10_IEQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low10_ieqv")
    BENCH_LOW10_EQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low10_eqv")
    BENCH_LOW8_IEQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low8_ieqv")
    BENCH_LOW8_EQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low8_eqv")
    BENCH_LOW5_IEQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low5_ieqv")
    BENCH_LOW5_EQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low5_eqv")

    SWAP_BENCH_LOW5_IEQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low5_swap")
    SWAP_BENCH_LOW8_EQV: str = str(Path(BENCHMARK_ROOT) / "muskit_low8_swap_eqv")

    FAM_LOW5_EQV: str = str(Path(BENCHMARK_ROOT) / "muskit_fam_low5_eqv")
    FAM_LOW5_IEQV: str = str(Path(BENCHMARK_ROOT) / "muskit_fam_low5_ieqv")

    RQ4_LOW5_ORIGINAL_EQV: str = str(Path(BENCHMARK_ROOT) / "rq4_low5_original_eqv")
    RQ4_LOW5_SWAP_EQV: str = str(Path(BENCHMARK_ROOT) / "rq4_low5_swap_eqv")
    RQ4_LOW5_PLAIN_IEQV: str = str(Path(BENCHMARK_ROOT) / "rq4_low5_plain_ieqv")
    RQ4_LOW5_SWAP_WRAPPED_IEQV: str = str(
        Path(BENCHMARK_ROOT) / "rq4_low5_swap_wrapped_ieqv"
    )


ADDRS = BenchmarkPaths
