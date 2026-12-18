from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict
from qiskit import QuantumCircuit


class MutantGenerator(ABC):
    @abstractmethod
    def load_all(self) -> Dict[str, QuantumCircuit]: ...
