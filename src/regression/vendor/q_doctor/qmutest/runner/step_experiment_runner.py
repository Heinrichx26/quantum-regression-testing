from __future__ import annotations

import datetime
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

from qiskit import QuantumCircuit

from ..core.io.py_module_loader import PyModuleCircuitLoader
from ..core.io.folder_mutants import FolderMutantGenerator
from ..core.factory.build import build_input_mutator
from ..core.reporting.summary import calculate_summary, write_reports


class StepExperimentRunner:
    """
    Run experiments over:
      Origin_Programs/*.py
      Mutated_Programs/Mutants_<stem>/*.py

    Refactor notes:
      - Centered around the new OracleBasedChunkMutationTester (no oracle / no kill computation).
      - Result persistence is handled by tester via record_root.
      - Runner keeps console prints; writes a human-friendly runtime log at record_root level.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_dir = Path(config.get("base_dir", "."))
        self.num_tests = int(config.get("num_tests_per_mutant", 10))
        self.seed = config.get("seed", None)
        self.verbose = bool(config.get("verbose", False))
        self.seed_pool_size = max(int(config.get("seed_pool_size", 1)), 1)
        self.summary_write_json = bool(config.get("summary_write_json", False))

        # runner logs (text reports etc.)
        self.log_dir = Path(config.get("log_dir", self.base_dir / "logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # result root (seed folders live here)
        self.record_root = config.get("record_root", None)
        self.record_root = str(self.record_root) if self.record_root else None
        if self.record_root:
            Path(self.record_root).mkdir(parents=True, exist_ok=True)

        # human-friendly runtime log (seed granularity)
        self.runtime_log_path = (
            (Path(self.record_root) / "runtime.log") if self.record_root else None
        )

        self.loader = PyModuleCircuitLoader(verbose=self.verbose)
        self._runtime_log_lock = threading.Lock()

        self.all_results: Dict[str, Any] = {}
        self._validate_directory_structure()

    # -------------------------
    # Helpers
    # -------------------------
    def _validate_directory_structure(self):
        origin_dir = self.base_dir / "Origin_Programs"
        mutated_dir = self.base_dir / "Mutated_Programs"
        if not origin_dir.exists():
            raise FileNotFoundError(f"Origin_Programs directory does not exist: {origin_dir}")
        if not mutated_dir.exists():
            raise FileNotFoundError(f"Mutated_Programs directory does not exist: {mutated_dir}")
        print(f"Original programs directory: {origin_dir}")
        print(f"Mutants directory: {mutated_dir}")
        if self.record_root:
            print(f"Record output directory: {self.record_root}")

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

    def _filter_original_files(self, original_files):
        program_names = self.config.get("program_names", None)
        if not program_names:
            return original_files

        allowed = set()
        for item in program_names:
            s = str(item)
            allowed.add(s)
            if s.endswith(".py"):
                allowed.add(s[:-3])
            else:
                allowed.add(f"{s}.py")

        return [
            fp
            for fp in original_files
            if fp.name in allowed or fp.stem in allowed
        ]

    def _append_runtime_log(self, line: str) -> None:
        """
        Human-friendly runtime log at record_root/runtime.log.
        Seed-granularity: one line per finished seed (or error/skip).
        """
        if self.runtime_log_path is None:
            return
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._runtime_log_lock:
            with open(self.runtime_log_path, "a", encoding="utf-8") as f:
                f.write(f"[{ts}] {line}\n")

    # -------------------------
    # Single experiment
    # -------------------------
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
                f"Original circuit: {original_circuit.num_qubits} qubits, "
                f"depth={original_circuit.depth()}, size={original_circuit.size()}"
            )
        except Exception as e:
            msg = f"{experiment_id} FAILED(load original): {e}"
            print(f"Failed to load original program: {e}")
            self._append_runtime_log(msg)
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "failed",
                "error": str(e),
            }

        # 2) locate mutants folder
        mutant_folder = self._find_mutant_folder(original_file.name)
        if mutant_folder is None:
            msg = f"{experiment_id} SKIPPED(no mutant folder)"
            print("No mutant folder found; skipping.")
            self._append_runtime_log(msg)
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
                msg = f"{experiment_id} SKIPPED(no mutants loaded)"
                print("No mutants were loaded; skipping.")
                self._append_runtime_log(msg)
                return {
                    "experiment_id": experiment_id,
                    "original_file": original_file.name,
                    "status": "skipped",
                    "reason": "no_mutants_loaded",
                }
            print(f"Loaded {len(mutants_dict)} mutants.")
        except Exception as e:
            msg = f"{experiment_id} ERROR(load mutants): {e}"
            print(f"Failed to load mutants: {e}")
            self._append_runtime_log(msg)
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "error",
                "error": str(e),
            }

        # 4) resolve params (per-program override)
        num_tests = int(program_cfg.get("num_tests_per_mutant", self.num_tests))

        # 5) build input mutator (suite-only)
        input_mutator = build_input_mutator(
            self.config, program_cfg, original_circuit.num_qubits
        )

        # 6) build tester (new chunk tester)
        tester_cls = self.config.get("tester_class", None)
        if tester_cls is None:
            from ..core.testing.oracle_based_chunk import OracleBasedChunkMutationTester

            tester_cls = OracleBasedChunkMutationTester

        tester_kwargs = dict(self.config.get("tester_config", {}))

        # IMPORTANT: pass record_root to tester so it writes:
        # record_root/<seed_name>/{run_meta.json,cases.jsonl,results.jsonl}
        if self.record_root:
            tester_kwargs.setdefault("record_file", self.record_root)

        tester = tester_cls(
            original_circuit=original_circuit,
            original_circuit_name=original_file.stem,
            mutants=mutants_dict,
            input_mutator=input_mutator,
            num_tests=num_tests,  # now treated as num_cases in generate_suite
            seed=self.seed,
            log_enabled=True,
            **tester_kwargs,
        )

        # per-experiment execution log file (optional; keep as before)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"experiment_{experiment_id}_{timestamp}.log"
        tester.log_file = str(log_file)

        # 7) run
        start_time = time.time()
        try:
            results = tester.run()
            elapsed = time.time() - start_time

            # Runner-level stats no longer include kill metrics
            test_stats = {
                "total_mutants": results.get("total_mutants", len(mutants_dict)),
                "elapsed_time": elapsed,
                "log_file": str(log_file),
                "tests_per_mutant": num_tests,
                "input_generator": getattr(
                    input_mutator,
                    "config_dict",
                    {"type": type(input_mutator).__name__} if input_mutator else None,
                ),
                "record_root": self.record_root,
                "seed_dir": results.get("seed_dir", None),
            }

            print("\nTest completed.")
            print(f"Total mutants: {test_stats['total_mutants']}")
            print(f"Cases per mutant: {num_tests}")
            print(f"Elapsed time: {elapsed:.2f}s")
            print(f"Log file: {log_file}")
            if test_stats["seed_dir"]:
                print(f"Result directory: {test_stats['seed_dir']}")

            # runtime log (seed granularity)
            self._append_runtime_log(
                f"{experiment_id} DONE mutants={test_stats['total_mutants']} "
                f"cases={num_tests} elapsed={elapsed:.2f}s "
                f"seed_dir={test_stats['seed_dir'] or '-'}"
            )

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
                },
                "status": "completed",
                "test_stats": test_stats,
                "results": results,
            }

        except Exception as e:
            elapsed = time.time() - start_time
            import traceback

            traceback.print_exc()
            self._append_runtime_log(
                f"{experiment_id} ERROR(run) elapsed={elapsed:.2f}s err={e}"
            )
            return {
                "experiment_id": experiment_id,
                "original_file": original_file.name,
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
                "elapsed_time": elapsed,
            }

    # -------------------------
    # All experiments
    # -------------------------
    def run_all_experiments(self) -> Dict[str, Any]:
        origin_dir = self.base_dir / "Origin_Programs"
        original_files = sorted(list(origin_dir.glob("*.py")))
        original_files = self._filter_original_files(original_files)

        print(f"\nFound {len(original_files)} original program files:")
        for i, f in enumerate(original_files):
            print(f"  {i + 1}. {f.name}")

        if not original_files:
            return {"status": "no_original_files"}

        total_start = time.time()
        planned_experiments = []
        used_ids = set(self.all_results.keys())
        for i, original_file in enumerate(original_files):
            experiment_id = original_file.stem
            if experiment_id in used_ids:
                experiment_id = f"{experiment_id}_{i}"
            used_ids.add(experiment_id)
            planned_experiments.append((i, original_file, experiment_id))

        def _run_one(idx: int, original_file: Path, experiment_id: str):
            print(f"\n{'#' * 80}")
            print(f"Running experiment {idx + 1}/{len(original_files)}: {experiment_id}")
            print(f"File: {original_file.name}")
            print(f"{'#' * 80}")
            result = self._run_single_experiment(original_file, experiment_id)
            return idx, experiment_id, result

        ordered_results: list[tuple[int, str, Dict[str, Any]]] = []
        if self.seed_pool_size <= 1 or len(planned_experiments) <= 1:
            for idx, original_file, experiment_id in planned_experiments:
                ordered_results.append(_run_one(idx, original_file, experiment_id))
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.seed_pool_size, len(planned_experiments)),
                thread_name_prefix="qmutest-seed",
            ) as executor:
                futures = {
                    executor.submit(_run_one, idx, original_file, experiment_id): (
                        idx,
                        experiment_id,
                    )
                    for idx, original_file, experiment_id in planned_experiments
                }
                for fut in as_completed(futures):
                    ordered_results.append(fut.result())

        for _, experiment_id, result in sorted(ordered_results, key=lambda x: x[0]):
            self.all_results[experiment_id] = result

        total_elapsed = time.time() - total_start

        report_file, text_report = write_reports(
            self.log_dir,
            self.config,
            self.all_results,
            total_elapsed,
            write_json=self.summary_write_json,
        )

        summary_stats = calculate_summary(self.all_results)

        print("\nSummary reports saved:")
        print(f"  Text report: {text_report}")
        if report_file is not None:
            print(f"  JSON report: {report_file}")
        if self.runtime_log_path:
            print(f"  Runtime log: {self.runtime_log_path}")

        return {
            "status": "completed",
            "total_experiments": len(self.all_results),
            "experiments": self.all_results,
            "summary": summary_stats,
            "total_time": total_elapsed,
            "runtime_log": (
                str(self.runtime_log_path) if self.runtime_log_path else None
            ),
            "record_root": self.record_root,
        }

    # -------------------------
    # Summary printing (no kill metrics)
    # -------------------------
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

        # The old calculate_summary may include kill stats; we simply won't print them.
        print("\nExperiment Results:")
        print("-" * 80)
        print(
            f"{'Experiment ID':<30} {'Status':<10} {'Mutants':<10} {'Elapsed(s)':<12} {'seed_dir'}"
        )
        print("-" * 80)

        for exp_id, exp in self.all_results.items():
            status = exp.get("status", "unknown")
            if status == "completed" and "test_stats" in exp:
                s = exp["test_stats"]
                m = s.get("total_mutants", "-")
                t = s.get("elapsed_time", 0.0)
                seed_dir = s.get("seed_dir", "-") or "-"
                print(f"{exp_id:<30} {status:<10} {str(m):<10} {t:<12.2f} {seed_dir}")
            else:
                reason = exp.get("reason", "") if status == "skipped" else ""
                err = exp.get("error", "") if status in ["failed", "error"] else ""
                msg = (reason or err)[:60]
                print(f"{exp_id:<30} {status:<10} {'-':<10} {'-':<12} {msg}")

        print("-" * 80)
        print(f"\nDetailed reports saved in: {self.log_dir}")
        if self.runtime_log_path:
            print(f"Runtime log: {self.runtime_log_path}")
        if self.record_root:
            print(f"Result directory: {self.record_root}")
        print("=" * 80)
