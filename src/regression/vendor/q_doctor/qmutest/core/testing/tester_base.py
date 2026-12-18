from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from qiskit import QuantumCircuit

from ..inputs.base import InputMutator


class MutationTester(ABC):
    def __init__(
        self,
        original_circuit: QuantumCircuit,
        original_circuit_name: str,
        mutants: Dict[str, QuantumCircuit],
        input_mutator: InputMutator,
        num_tests: int,
        seed: Optional[int] = None,
        log_enabled: bool = True,
    ):
        self.original_circuit = original_circuit
        self.original_circuit_name = original_circuit_name
        self.seed_name = str(original_circuit_name)
        self.mutants = mutants
        self.input_mutator = input_mutator
        self.num_tests = int(num_tests)
        self.seed = seed
        self.log_enabled = bool(log_enabled)
        self.log_file: Optional[str] = None

    @abstractmethod
    def run(self) -> Dict[str, Any]: ...
