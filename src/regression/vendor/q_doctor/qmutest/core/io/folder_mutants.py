from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from qiskit import QuantumCircuit

from ..errors import MutantLoadError
from .mutants_base import MutantGenerator
from .py_module_loader import PyModuleCircuitLoader


class FolderMutantGenerator(MutantGenerator):
    def __init__(
        self,
        folder_path: str | Path,
        original_circuit: Optional[QuantumCircuit],
        file_extension: str = ".py",
        verbose: bool = False,
        loader: Optional[PyModuleCircuitLoader] = None,
    ):
        self.folder_path = Path(folder_path)
        self.original_circuit = original_circuit
        self.file_extension = file_extension
        self.verbose = verbose
        self.loader = loader or PyModuleCircuitLoader(verbose=verbose)

    def load_all(self) -> Dict[str, QuantumCircuit]:
        if not self.folder_path.exists():
            raise MutantLoadError(f"mutant directory does not exist: {self.folder_path}")

        out: Dict[str, QuantumCircuit] = {}
        files = sorted(self.folder_path.glob(f"*{self.file_extension}"))
        if self.verbose:
            print(f"[mutants] scan {self.folder_path} -> {len(files)} files")

        for fp in files:
            try:
                qc = self.loader.load(fp)
                out[fp.stem] = qc
            except Exception as e:
                if self.verbose:
                    print(f"[mutant-skip] {fp.name}: {e}")

        return out
