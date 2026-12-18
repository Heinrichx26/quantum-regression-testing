# qmutest/core/testing/aer_config.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class AerAutoPolicy:
    cpu_max_qubits: int = 18

    cpu_method: str = "statevector"
    gpu_method: str = "statevector"

    cpu_threads: Optional[int] = None
    cpu_parallel_experiments: Optional[int] = None
    cpu_parallel_shots: Optional[int] = None

    gpu_parallel_experiments: Optional[int] = None
    gpu_parallel_shots: Optional[int] = None


def pick_aer_run_option(num_qubits: int, policy: AerAutoPolicy) -> Dict[str, Any]:
    n = int(num_qubits)
    if n <= 0:
        raise RuntimeError("Execute empty circuit with width zero. Check dataset.")

    if n <= int(policy.cpu_max_qubits):
        opt: Dict[str, Any] = {"method": str(policy.cpu_method), "device": "CPU"}
        if policy.cpu_threads is not None:
            opt["max_parallel_threads"] = int(policy.cpu_threads)
        if policy.cpu_parallel_experiments is not None:
            opt["max_parallel_experiments"] = int(policy.cpu_parallel_experiments)
        if policy.cpu_parallel_shots is not None:
            opt["max_parallel_shots"] = int(policy.cpu_parallel_shots)
        return opt

    opt: Dict[str, Any] = {"method": str(policy.gpu_method), "device": "GPU"}
    if policy.gpu_parallel_experiments is not None:
        opt["max_parallel_experiments"] = int(policy.gpu_parallel_experiments)
    if policy.gpu_parallel_shots is not None:
        opt["max_parallel_shots"] = int(policy.gpu_parallel_shots)
    return opt
