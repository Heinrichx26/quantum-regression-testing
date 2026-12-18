from __future__ import annotations

import importlib.util
from pathlib import Path

from qiskit import QuantumCircuit

from ..errors import CircuitLoadError
from .loader_base import CircuitLoader


class PyModuleCircuitLoader(CircuitLoader):
    """
    Load a python file that defines:
        qc = QuantumCircuit(...)
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def load(self, file_path: Path) -> QuantumCircuit:
        try:
            spec = importlib.util.spec_from_file_location(
                file_path.stem, str(file_path)
            )
            if spec is None or spec.loader is None:
                raise CircuitLoadError(f"failed to create module spec: {file_path}")

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[attr-defined]

            qc = getattr(module, "qc", None)
            if qc is None or not isinstance(qc, QuantumCircuit):
                raise CircuitLoadError(f"{file_path} does not define qc=QuantumCircuit")

            return qc

        except Exception as e:
            raise CircuitLoadError(f"failed to load {file_path}: {e}") from e
