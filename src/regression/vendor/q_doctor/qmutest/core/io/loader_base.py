from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from qiskit import QuantumCircuit


class CircuitLoader(ABC):
    @abstractmethod
    def load(self, file_path: Path) -> QuantumCircuit: ...
