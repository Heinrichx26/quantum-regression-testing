from __future__ import annotations

import datetime
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from qiskit import QuantumCircuit

from ..core.io.py_module_loader import PyModuleCircuitLoader
from ..core.io.folder_mutants import FolderMutantGenerator
from ..core.testing.oracle_based import OracleBasedMutationTester
from ..core.factory.build import build_input_mutator
from ..core.reporting.summary import calculate_summary, write_reports


class ExperimentRunner:
    """
    Run experiments over:
      Origin_Programs/*.py  (each defines qc=QuantumCircuit)
      Mutated_Programs/Mutants_<stem>/*.py (each defines qc=QuantumCircuit)
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_dir = Path(config.get("base_dir", "."))
        self.num_tests = int(config.get("num_tests_per_mutant", 10))
        self.seed = config.get("seed", None)
        self.verbose = bool(config.get("verbose", False))

        self.log_dir = Path(config.get("log_dir", self.base_dir / "logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.loader = PyModuleCircuitLoader(verbose=self.verbose)

        self.all_results: Dict[str, Any] = {}
        self._validate_directory_structure()

    def _validate_directory_structure(self):
        origin_dir = self.base_dir / "Origin_Programs"
        mutated_dir = self.base_dir / "Mutated_Programs"
        if not origin_dir.exists():
            raise FileNotFoundError(f"Origin_Programs directory does not exist: {origin_dir}")
        if not mutated_dir.exists():
            raise FileNotFoundError(f"Mutated_Programs directory does not exist: {mutated_dir}")
        print(f"Original programs directory: {origin_dir}")
        print(f"Mutants directory: {mutated_dir}")

    def _load_single_program_py(self, file_path: Path) -> QuantumCircuit:
        return self.loader.load(file_path)

    def _find_mutant_folder(self, original_program_name: str) -> Optional[Path]:
        program_stem = original_program_name.replace(".py", "")
        mutant_folder_name = f"Mutants_{program_stem}"
        mutant_folder = self.base_dir / "Mutated_Programs" / mutant_folder_name
        if not mutant_folder.exists():
            if self.verbose:
                print(f"Warning: mutant folder not found: {mutant_folder_name}")
            return None
        return mutant_folder

    def _get_program_specific_config(self, program_name: str) -> Dict[str, Any]:
        specific_configs = self.config.get("program_specific_configs", {})
        program_key = program_name.replace(".py", "")
        return specific_configs.get(program_key, {})

    def _run_single_experiment(
        self, original_file: Path, experiment_id: str
    ) -> Dict[str, Any]:
        print(f"\n{'=' * 70}")
        print(f"Starting experiment: {experiment_id}")
        print(f"Original program: {original_file.name}")
        print(f"{'=' * 70}")

        program_cfg = self._get_program_specific_config(original_file.name)

        # 1) load original
        try:
            original_circuit = self._load_single_program_py(original_file)
            print(
                f"Original circuit: {original_circuit.num_qubits} qubits, depth={original_circuit.depth()}, size={original_circuit.size()}"
            )
        except Exception as e:
            print(f"Failed to load original program: {e}")
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "failed",
                "error": str(e),
            }

        # 2) locate mutants folder
        mutant_folder = self._find_mutant_folder(original_file.name)
        if mutant_folder is None:
            print("No mutant folder found; skipping.")
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "skipped",
                "reason": "no_mutant_folder",
            }

        # 3) load mutants dict[name -> circuit]
        try:
            mg = FolderMutantGenerator(
                folder_path=str(mutant_folder),
                original_circuit=original_circuit,
                file_extension=".py",
                verbose=self.verbose,
                loader=self.loader,
            )
            mutants_dict = mg.load_all()
            if not mutants_dict:
                print("No mutants were loaded; skipping.")
                return {
                    "experiment_id": experiment_id,
                    "original_file": original_file.name,
                    "status": "skipped",
                    "reason": "no_mutants_loaded",
                }
            print(f"Loaded {len(mutants_dict)} mutants.")
        except Exception as e:
            print(f"Failed to load mutants: {e}")
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "error",
                "error": str(e),
            }

        # 4) resolve params (per-program override)
        num_tests = int(program_cfg.get("num_tests_per_mutant", self.num_tests))

        # 5) build input mutator
        input_mutator = None
        inputs_log_file = None  # kept for backward-compat; not used now

        tester_cls = self.config.get("tester_class", None)
        if tester_cls is None:
            from ..core.testing.oracle_based_chunk import OracleBasedChunkMutationTester

            tester_cls = OracleBasedChunkMutationTester

        # 5.1) build input mutator (suite-only; no InputPlan anymore)
        input_mutator = build_input_mutator(
            self.config, program_cfg, original_circuit.num_qubits
        )

        # 6) build tester (suite-only chunk tester)
        tester_kwargs = dict(self.config.get("tester_config", {}))

        tester = tester_cls(
            original_circuit=original_circuit,
            original_circuit_name=original_file.stem,
            mutants=mutants_dict,
            input_mutator=input_mutator,
            num_tests=num_tests,  # NOTE: now treated as num_cases passed to generate_suite(..., num_cases=num_tests)
            seed=self.seed,
            log_enabled=True,
            **tester_kwargs,
        )

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        # 8) per-experiment execution log (separate from inputs log)
        log_file = self.log_dir / f"experiment_{experiment_id}_{timestamp}.log"
        tester.log_file = str(log_file)

        # 8) run
        start_time = time.time()
        try:
            results = tester.run()
            elapsed = time.time() - start_time

            test_stats = {
                "total_mutants": results["total_mutants"],
                "killed_mutants": results["killed_mutants"],
                "kill_rate": results["kill_rate"],
                "elapsed_time": elapsed,
                "log_file": str(log_file),
                "tests_per_mutant": num_tests,
                "inputs_log_file": str(inputs_log_file),
                "input_generator": getattr(
                    input_mutator,
                    "config_dict",
                    {"type": type(input_mutator).__name__} if input_mutator else None,
                ),
            }

            print("\nTest completed.")
            print(f"Total mutants: {results['total_mutants']}")
            print(f"Killed mutants: {results['killed_mutants']}")
            print(f"Kill Rate: {results['kill_rate']:.2%}")
            print(f"Tests per mutant: {num_tests}")
            print(f"Elapsed time: {elapsed:.2f}s")
            print(f"Log file: {log_file}")

            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "original_circuit_info": {
                    "num_qubits": original_circuit.num_qubits,
                    "depth": original_circuit.depth(),
                    "size": original_circuit.size(),
                },
                "mutant_info": {
                    "folder": str(mutant_folder),
                    "count": len(mutants_dict),
                    "file_mapping": {
                        name: str(mutant_folder / f"{name}.py")
                        for name in mutants_dict.keys()
                    },
                },
                "status": "completed",
                "test_stats": test_stats,
                "results": results,
            }

        except Exception as e:
            elapsed = time.time() - start_time
            import traceback

            traceback.print_exc()
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
                "elapsed_time": elapsed,
            }

    def run_all_experiments(self) -> Dict[str, Any]:
        origin_dir = self.base_dir / "Origin_Programs"
        original_files = sorted(list(origin_dir.glob("*.py")))

        print(f"\nFound {len(original_files)} original program files:")
        for i, f in enumerate(original_files):
            print(f"  {i + 1}. {f.name}")

        if not original_files:
            return {"status": "no_original_files"}

        total_start = time.time()

        for i, original_file in enumerate(original_files):
            experiment_id = original_file.stem
            if experiment_id in self.all_results:
                experiment_id = f"{experiment_id}_{i}"

            print(f"\n{'#' * 80}")
            print(f"Running experiment {i + 1}/{len(original_files)}: {experiment_id}")
            print(f"File: {original_file.name}")
            print(f"{'#' * 80}")

            self.all_results[experiment_id] = self._run_single_experiment(
                original_file, experiment_id
            )
            time.sleep(0.2)

        total_elapsed = time.time() - total_start
        report_file, text_report = write_reports(
            self.log_dir, self.config, self.all_results, total_elapsed
        )

        summary_stats = calculate_summary(self.all_results)
        print("\nSummary reports saved:")
        print(f"  Text report: {text_report}")
        if report_file is not None:
            print(f"  JSON report: {report_file}")

        return {
            "status": "completed",
            "total_experiments": len(self.all_results),
            "experiments": self.all_results,
            "summary": summary_stats,
            "total_time": total_elapsed,
        }

    def print_summary(self):
        if not self.all_results:
            print("No experiments have been run yet.")
            return

        summary = calculate_summary(self.all_results)

        print("\n" + "=" * 80)
        print("Quantum Program Mutation Testing Summary (qmutest)")
        print("=" * 80)
        print(f"Total experiments: {summary['total_experiments']}")
        print(f"Completed: {summary['completed']}")
        print(f"Failed: {summary['failed']}")
        print(f"Skipped: {summary['skipped']}")

        if summary["total_mutants"] > 0:
            print("\nMutant Statistics:")
            print(f"  Mutant folders: {summary['total_mutant_folders']}")
            print(f"  Total mutants: {summary['total_mutants']}")
            if summary.get("kill_metrics_available"):
                print(f"  Total killed: {summary['total_killed']}")
                print(f"  Overall Kill Rate: {summary['overall_kill_rate']:.2%}")
            else:
                print("  Kill metrics: N/A")

        if summary.get("kill_rate_stats"):
            stats = summary["kill_rate_stats"]
            print("\nKill Rate Distribution:")
            print(f"  Mean: {stats['mean']:.2%}")
            print(f"  Std: {stats['std']:.4f}")
            print(f"  Range: [{stats['min']:.2%}, {stats['max']:.2%}]")

        print("\nExperiment Results:")
        print("-" * 80)
        print(f"{'Experiment ID':<30} {'Status':<10} {'Mutants':<8} {'Kill Rate':<20}")
        print("-" * 80)

        for exp_id, exp in self.all_results.items():
            status = exp.get("status", "unknown")
            if status == "completed" and "test_stats" in exp:
                s = exp["test_stats"]
                m = s["total_mutants"]
                k = s["killed_mutants"]
                kr = s["kill_rate"]
                print(f"{exp_id:<30} {status:<10} {m:<8} {kr:.2%} ({k}/{m})")
            else:
                reason = exp.get("reason", "") if status == "skipped" else ""
                err = exp.get("error", "") if status in ["failed", "error"] else ""
                msg = (reason or err)[:60]
                print(f"{exp_id:<30} {status:<10} {'-':<8} {msg}")

        print("-" * 80)
        print(f"\nDetailed reports saved in: {self.log_dir}")
        print("=" * 80)
