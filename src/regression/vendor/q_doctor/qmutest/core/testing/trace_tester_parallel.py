from __future__ import annotations

import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit

from .aer_runner import AerBatchRunner, AerRunConfig
from .trace_tester_profiled import ProfiledTraceChunkMutationTester


class ParallelPreloadTraceChunkMutationTester(ProfiledTraceChunkMutationTester):
    """
    Parallel tester that:
      - canonicalizes all probes / measures / mutants up front
      - treats mutant execution as a flat case x mutant grid
      - bundles final Aer submissions directly from that flat grid
      - gives each worker thread its own AerBatchRunner
      - keeps result records in memory and writes them in one sequential pass

    This avoids lazy mutant cache lookups during execution and increases
    CPU/GPU overlap by allowing multiple Aer submit/wait loops in parallel.
    """

    def __init__(
        self,
        *args,
        batch_pool_size: Optional[int] = None,
        cross_case_batch_circuits: Optional[int] = None,
        cross_case_seed_batch_circuits: Optional[int] = None,
        single_seed_exec_mode: Optional[str] = None,
        single_job_submission: Optional[bool] = None,
        store_results_in_memory: Optional[bool] = None,
        disable_batch_pool: Optional[bool] = None,
        **kwargs,
    ):
        default_pool = max(
            1,
            min(
                4,
                int(os.environ.get("QUMUTEST_BATCH_POOL_SIZE", os.cpu_count() or 1)),
            ),
        )
        self.batch_pool_size = max(
            1,
            int(batch_pool_size if batch_pool_size is not None else default_pool),
        )
        default_cross_case = int(
            os.environ.get("QUMUTEST_CROSS_CASE_BATCH_CIRCUITS", "0")
        )
        self.cross_case_batch_circuits = max(
            0,
            int(
                cross_case_batch_circuits
                if cross_case_batch_circuits is not None
                else default_cross_case
            ),
        )
        default_seed_cross_case = int(
            os.environ.get(
                "QUMUTEST_CROSS_CASE_SEED_BATCH_CIRCUITS",
                str(self.cross_case_batch_circuits),
            )
        )
        self.cross_case_seed_batch_circuits = max(
            0,
            int(
                cross_case_seed_batch_circuits
                if cross_case_seed_batch_circuits is not None
                else default_seed_cross_case
            ),
        )
        single_job_env = str(
            os.environ.get("QUMUTEST_SINGLE_JOB_PER_SEED", "0")
        ).strip().lower()
        self.single_job_submission = bool(
            single_job_submission
            if single_job_submission is not None
            else single_job_env not in {"0", "false", "no", "off"}
        )
        disable_batch_pool_env = str(
            os.environ.get("QUMUTEST_DISABLE_BATCH_POOL", "1")
        ).strip().lower()
        self.disable_batch_pool = bool(
            disable_batch_pool
            if disable_batch_pool is not None
            else disable_batch_pool_env not in {"0", "false", "no", "off"}
        )
        self.single_seed_exec_mode = str(
            single_seed_exec_mode
            if single_seed_exec_mode is not None
            else os.environ.get("QUMUTEST_SINGLE_SEED_EXEC_MODE", "threaded")
        ).strip().lower()
        if self.single_seed_exec_mode not in {"threaded", "serial"}:
            raise ValueError(
                "single_seed_exec_mode must be 'threaded' or 'serial', got "
                f"{self.single_seed_exec_mode!r}"
            )
        if self.single_job_submission or self.disable_batch_pool:
            # Both the single-job path and the streaming-chunk path use a single
            # Aer backend per seed and avoid any tester-side batch thread pool.
            self.single_seed_exec_mode = "serial"
            self.batch_pool_size = 1
        store_results_env = str(
            os.environ.get("QUMUTEST_STORE_RESULTS_IN_MEMORY", "0")
        ).strip().lower()
        self.store_results_in_memory = bool(
            store_results_in_memory
            if store_results_in_memory is not None
            else store_results_env not in {"0", "false", "no", "off"}
        )
        self._worker_local = threading.local()
        requested_batch_size = int(kwargs.get("batch_size", 32))
        self.effective_batch_size = max(
            1,
            int(self.cross_case_batch_circuits)
            if self.cross_case_batch_circuits > 0
            else requested_batch_size,
        )
        kwargs["batch_size"] = int(self.effective_batch_size)
        super().__init__(*args, **kwargs)
        self.aer_runner.cfg.batch_size = int(self.effective_batch_size)

    @staticmethod
    def _observe_key(observe: Any) -> str:
        return json.dumps(
            {
                "type": getattr(observe, "type", None),
                "options": getattr(observe, "options", None) or {},
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _uniform_observe_payload(self) -> Optional[Dict[str, Any]]:
        if not self.inputs:
            return None
        first = self.inputs[0].observe
        all_same = all(
            (
                ic.observe.type == first.type
                and (ic.observe.options or {}) == (first.options or {})
            )
            for ic in self.inputs
        )
        if not all_same:
            return None
        return {"type": first.type, "options": first.options or {}}

    def _write_run_meta_once(self) -> None:
        p = self._path_run_meta()
        if p is None:
            return
        if p.exists():
            return

        observe_uniform = self._uniform_observe_payload()
        cross_case_enabled = bool(self.cross_case_batch_circuits > 0)

        meta = {
            "original_circuit": self.original_circuit_name,
            "num_qubits": int(self.original_circuit.num_qubits),
            "num_cases_requested": int(self.num_tests),
            "num_cases_returned": int(len(self.inputs)),
            "input_mutator": type(self.input_mutator).__name__,
            "input_mutator_config": getattr(self.input_mutator, "config_dict", {}),
            "num_mutants": int(len(self.mutants)),
            "tester": type(self).__name__,
            "aer_options_effective": self.aer_runner.effective_options(),
            "batch_size_config": int(self.effective_batch_size),
            "batch_pool_size": int(self.batch_pool_size),
            "cross_case_batch_circuits": int(self.cross_case_batch_circuits),
            "cross_case_seed_batch_circuits": int(
                self.cross_case_seed_batch_circuits
            ),
            "single_seed_exec_mode": self.single_seed_exec_mode,
            "single_job_submission": bool(self.single_job_submission),
            "disable_batch_pool": bool(self.disable_batch_pool),
            "store_results_in_memory": bool(self.store_results_in_memory),
            "suite_meta": dict(self._suite_meta),
            "observe_uniform": observe_uniform,
            "execution_strategy": (
                "serial_preload_single_submission"
                if self.single_job_submission
                else "serial_preload_streaming_chunks"
                if cross_case_enabled and self.disable_batch_pool
                else "serial_preload_streaming"
                if self.disable_batch_pool
                else
                "serial_preload_cross_case_batches"
                if cross_case_enabled and self.single_seed_exec_mode == "serial"
                else "parallel_preload_cross_case_batches"
                if cross_case_enabled
                else "serial_preload_batches"
                if self.single_seed_exec_mode == "serial"
                else "parallel_preload_batches"
            ),
        }

        with open(p, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _counts_from_observation(obs: Any) -> Dict[str, int]:
        counts = obs.get("counts") if isinstance(obs, dict) else None
        if counts is None:
            raise RuntimeError(
                "Expected counts in observation payload, but got none. Ensure return_counts=True."
            )
        return counts

    @staticmethod
    def _snapshot_runner_prof(runner: AerBatchRunner) -> Dict[str, float]:
        return {k: float(v) for k, v in runner._prof.items()}

    @staticmethod
    def _merge_profile(dst: Dict[str, float], src: Dict[str, float]) -> None:
        for key, value in src.items():
            dst[key] = float(dst.get(key, 0.0) + value)

    @staticmethod
    def _scale_profile(src: Dict[str, float], factor: float) -> Dict[str, float]:
        return {key: float(value) * float(factor) for key, value in src.items()}

    def _build_seed_case_bundles(
        self, case_indexes: Sequence[int], observe_keys: Sequence[str]
    ) -> List[List[int]]:
        if self.single_job_submission:
            bundles: List[List[int]] = []
            current: List[int] = []
            current_key: Optional[str] = None
            for case_index in case_indexes:
                obs_key = observe_keys[case_index]
                if current and current_key != obs_key:
                    bundles.append(current)
                    current = []
                    current_key = None
                if not current:
                    current_key = obs_key
                current.append(case_index)
            if current:
                bundles.append(current)
            return bundles

        target = int(self.cross_case_seed_batch_circuits)
        if target <= 0:
            return [[idx] for idx in case_indexes]

        bundles: List[List[int]] = []
        current: List[int] = []
        current_key: Optional[str] = None

        for case_index in case_indexes:
            obs_key = observe_keys[case_index]
            if current and (current_key != obs_key or len(current) + 1 > target):
                bundles.append(current)
                current = []
                current_key = None

            if not current:
                current_key = obs_key
            current.append(case_index)

        if current:
            bundles.append(current)

        return bundles

    def _build_mutant_task_bundles(
        self,
        *,
        num_cases: int,
        num_mutants: int,
        observe_keys: Sequence[str],
    ) -> List[List[Dict[str, Any]]]:
        if num_mutants <= 0:
            return []

        if self.single_job_submission:
            bundles: List[List[Dict[str, Any]]] = []
            current: List[Dict[str, Any]] = []
            current_key: Optional[str] = None
            for t in range(num_cases):
                obs_key = observe_keys[t]
                if current and current_key != obs_key:
                    bundles.append(current)
                    current = []
                    current_key = None
                if not current:
                    current_key = obs_key
                current.append(
                    {
                        "case_index": int(t),
                        "mutant_start": 0,
                        "mutant_end": int(num_mutants),
                    }
                )
            if current:
                bundles.append(current)
            return bundles

        target = max(
            1,
            int(self.cross_case_batch_circuits)
            if int(self.cross_case_batch_circuits) > 0
            else int(num_mutants),
        )

        bundles: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        current_key: Optional[str] = None
        current_circuit_count = 0

        for t in range(num_cases):
            obs_key = observe_keys[t]
            mutant_start = 0
            while mutant_start < num_mutants:
                if current and current_key != obs_key:
                    bundles.append(current)
                    current = []
                    current_key = None
                    current_circuit_count = 0

                if not current:
                    current_key = obs_key

                remaining = int(target - current_circuit_count)
                if remaining <= 0:
                    bundles.append(current)
                    current = []
                    current_key = None
                    current_circuit_count = 0
                    continue

                mutant_end = min(num_mutants, mutant_start + remaining)
                item_circuit_count = int(mutant_end - mutant_start)
                current.append(
                    {
                        "case_index": int(t),
                        "mutant_start": int(mutant_start),
                        "mutant_end": int(mutant_end),
                    }
                )
                current_circuit_count += item_circuit_count
                mutant_start = mutant_end

                if current_circuit_count >= target:
                    bundles.append(current)
                    current = []
                    current_key = None
                    current_circuit_count = 0

        if current:
            bundles.append(current)

        return bundles

    def _build_worker_runner(self) -> AerBatchRunner:
        cfg = self.aer_runner.cfg
        return AerBatchRunner(
            AerRunConfig(
                run_option=dict(self.run_opt),
                batch_size=int(self.effective_batch_size),
                job_timeout_seconds=int(cfg.job_timeout_seconds),
                optimization_level=int(cfg.optimization_level),
                seed_simulator=cfg.seed_simulator,
                seed_transpiler=cfg.seed_transpiler,
                pipeline_buffer_size=int(cfg.pipeline_buffer_size),
            )
        )

    def _get_worker_runner(self) -> AerBatchRunner:
        runner = getattr(self._worker_local, "runner", None)
        if runner is None:
            runner = self._build_worker_runner()
            self._worker_local.runner = runner
        return runner

    def _execute_seed_task(
        self,
        *,
        case_index: int,
        probe_dec: QuantumCircuit,
        original_program: QuantumCircuit,
        measure_dec: Optional[QuantumCircuit],
        observe,
    ) -> Dict[str, Any]:
        t_compose = time.perf_counter()
        seed_circuit = self._compose_exec_circuit(
            probe_dec, original_program, measure_dec
        )
        compose_sec = float(time.perf_counter() - t_compose)

        runner = self._get_worker_runner()
        aer_before = self._snapshot_runner_prof(runner)
        t_run = time.perf_counter()
        obs_list = runner.run_observations([seed_circuit], observe)
        run_sec = float(time.perf_counter() - t_run)
        aer_delta = self._aer_prof_delta(aer_before, self._snapshot_runner_prof(runner))

        if len(obs_list) != 1:
            raise RuntimeError(
                f"Seed batch returned mismatched results: got {len(obs_list)} obs for 1 circuit"
            )

        return {
            "case_index": int(case_index),
            "record": {
                "type": "result",
                "program": {"kind": "seed"},
                "case_id": self._case_id(case_index),
                "counts": self._counts_from_observation(obs_list[0]),
            },
            "compose_sec": compose_sec,
            "run_sec": run_sec,
            "aer_profile": aer_delta,
        }

    def _execute_seed_bundle_task(
        self,
        *,
        case_indexes: Sequence[int],
        probe_dec_list: Sequence[QuantumCircuit],
        original_program: QuantumCircuit,
        measure_dec_list: Sequence[Optional[QuantumCircuit]],
        observes: Sequence[Any],
    ) -> Dict[str, Any]:
        exec_circs: List[QuantumCircuit] = []
        compose_secs: List[float] = []
        first_observe = observes[case_indexes[0]]
        first_observe_key = self._observe_key(first_observe)

        for case_index in case_indexes:
            if self._observe_key(observes[case_index]) != first_observe_key:
                raise RuntimeError("Seed bundle mixed incompatible observe specs")

            t_compose = time.perf_counter()
            exec_circs.append(
                self._compose_exec_circuit(
                    probe_dec_list[case_index],
                    original_program,
                    measure_dec_list[case_index],
                )
            )
            compose_secs.append(float(time.perf_counter() - t_compose))

        runner = self._get_worker_runner()
        aer_before = self._snapshot_runner_prof(runner)
        t_run = time.perf_counter()
        obs_list = runner.run_observations(exec_circs, first_observe)
        run_sec = float(time.perf_counter() - t_run)
        aer_delta = self._aer_prof_delta(aer_before, self._snapshot_runner_prof(runner))

        if len(obs_list) != len(exec_circs):
            raise RuntimeError(
                "Seed bundle returned mismatched results: "
                f"got {len(obs_list)} obs for {len(exec_circs)} circuits"
            )

        per_item_run_sec = run_sec / float(max(len(case_indexes), 1))
        per_item_profile = self._scale_profile(
            aer_delta, 1.0 / float(max(len(case_indexes), 1))
        )

        return {
            "items": [
                {
                    "case_index": int(case_index),
                    "record": {
                        "type": "result",
                        "program": {"kind": "seed"},
                        "case_id": self._case_id(case_index),
                        "counts": self._counts_from_observation(obs),
                    },
                    "compose_sec": float(compose_sec),
                    "run_sec": float(per_item_run_sec),
                    "aer_profile": dict(per_item_profile),
                }
                for case_index, obs, compose_sec in zip(
                    case_indexes, obs_list, compose_secs
                )
            ]
        }

    def _execute_mutant_bundle_task(
        self,
        *,
        bundle_items: Sequence[Dict[str, Any]],
        probe_dec_list: Sequence[QuantumCircuit],
        measure_dec_list: Sequence[Optional[QuantumCircuit]],
        observes: Sequence[Any],
        mutant_names_all: Sequence[str],
        mutant_circuits_all: Sequence[QuantumCircuit],
    ) -> Dict[str, Any]:
        exec_circs: List[QuantumCircuit] = []
        spans: List[Tuple[Dict[str, Any], int, int, float]] = []
        first_case_index = int(bundle_items[0]["case_index"])
        first_observe = observes[first_case_index]
        first_observe_key = self._observe_key(first_observe)

        for item in bundle_items:
            case_index = int(item["case_index"])
            if self._observe_key(observes[case_index]) != first_observe_key:
                raise RuntimeError("Mutant bundle mixed incompatible observe specs")

            mutant_start = int(item["mutant_start"])
            mutant_end = int(item["mutant_end"])
            mutant_circuits = mutant_circuits_all[mutant_start:mutant_end]
            t_compose = time.perf_counter()
            local_exec_circs = [
                self._compose_exec_circuit(
                    probe_dec_list[case_index],
                    mutant_circuit,
                    measure_dec_list[case_index],
                )
                for mutant_circuit in mutant_circuits
            ]
            compose_sec = float(time.perf_counter() - t_compose)
            start = len(exec_circs)
            exec_circs.extend(local_exec_circs)
            end = len(exec_circs)
            spans.append((item, start, end, compose_sec))

        runner = self._get_worker_runner()
        aer_before = self._snapshot_runner_prof(runner)
        t_run = time.perf_counter()
        obs_list = runner.run_observations(exec_circs, first_observe)
        run_sec = float(time.perf_counter() - t_run)
        aer_delta = self._aer_prof_delta(aer_before, self._snapshot_runner_prof(runner))

        if len(obs_list) != len(exec_circs):
            raise RuntimeError(
                "Aer bundle returned mismatched results: "
                f"got {len(obs_list)} obs for {len(exec_circs)} circuits"
            )

        total_circuits = float(max(len(exec_circs), 1))
        outputs: List[Dict[str, Any]] = []
        for item, start, end, compose_sec in spans:
            case_index = int(item["case_index"])
            mutant_start = int(item["mutant_start"])
            mutant_end = int(item["mutant_end"])
            mutant_names = mutant_names_all[mutant_start:mutant_end]
            local_obs = obs_list[start:end]
            cid = self._case_id(case_index)
            weight = float(end - start) / total_circuits
            outputs.append(
                {
                    "case_index": case_index,
                    "mutant_start": mutant_start,
                    "mutant_end": mutant_end,
                    "records": [
                        {
                            "type": "result",
                            "program": {"kind": "mutant", "name": mutant_name},
                            "case_id": cid,
                            "counts": self._counts_from_observation(obs_mut),
                        }
                        for mutant_name, obs_mut in zip(mutant_names, local_obs)
                    ],
                    "compose_sec": float(compose_sec),
                    "run_sec": float(run_sec) * weight,
                    "aer_profile": self._scale_profile(aer_delta, weight),
                    "circuit_count": int(end - start),
                }
            )

        return {"items": outputs, "bundle_circuits": int(len(exec_circs))}

    def _write_result_records(self, records: List[Dict[str, Any]]) -> None:
        results_path = self._path_results()
        if results_path is None:
            return
        for rec in records:
            self._append_jsonl(results_path, rec)

    def run(self) -> Dict[str, Any]:
        profile: Dict[str, Any] = {
            "tester": type(self).__name__,
            "original_circuit": str(self.original_circuit_name),
            "num_qubits": int(self.num_qubits),
            "num_cases": int(len(self.inputs)),
            "num_mutants": int(len(self.mutants)),
            "batch_size_config": int(self.effective_batch_size),
            "batch_pool_size": int(self.batch_pool_size),
            "cross_case_batch_circuits": int(self.cross_case_batch_circuits),
            "cross_case_seed_batch_circuits": int(
                self.cross_case_seed_batch_circuits
            ),
            "mutant_partitioning": "flat_case_mutant_grid",
            "single_seed_exec_mode": self.single_seed_exec_mode,
            "single_job_submission": bool(self.single_job_submission),
            "disable_batch_pool": bool(self.disable_batch_pool),
            "store_results_in_memory": bool(self.store_results_in_memory),
            "aer_options_effective": self.aer_runner.effective_options(),
            "phases_sec": {},
            "per_case_sec": [],
            "aer_profile_total_sec": {},
            "status": "running",
        }
        total_t0 = time.perf_counter()

        try:
            seed_name = str(self.original_circuit_name)
            num_cases = int(len(self.inputs))
            num_mutants = int(len(self.mutants))

            self._rt(
                f"START seed={seed_name} qubits={self.num_qubits} cases={num_cases} "
                f"mutants={num_mutants} pool={self.batch_pool_size} "
                f"mode={self.single_seed_exec_mode} "
                f"single_job={self.single_job_submission} "
                f"cross_case={self.cross_case_batch_circuits} "
                f"aer={self.aer_runner.effective_options()}"
            )

            if not self.inputs:
                dt = time.perf_counter() - total_t0
                profile["status"] = "empty_suite"
                profile["phases_sec"]["total"] = float(dt)
                profile_path = self._write_profile(profile)
                self._rt(
                    f"END   seed={seed_name} status=EMPTY_SUITE elapsed={self._fmt_sec(dt)}"
                )
                return {
                    "total_mutants": len(self.mutants),
                    "suite_meta": dict(self._suite_meta),
                    "num_tests_effective": 0,
                    "record_root": self.record_root,
                    "seed_dir": str(self._seed_out_dir()) if self._seed_out_dir() else None,
                    "seconds": float(dt),
                    "profile_path": profile_path,
                }

            t0 = time.perf_counter()
            probe_dec_list: List[QuantumCircuit] = [
                self._canonicalize_probe(ic.qc_in) for ic in self.inputs
            ]
            profile["phases_sec"]["probe_canonicalize_total"] = float(
                time.perf_counter() - t0
            )

            t0 = time.perf_counter()
            measure_dec_list = [
                self._canonicalize_measure(ic.qc_measure) for ic in self.inputs
            ]
            profile["phases_sec"]["measure_canonicalize_total"] = float(
                time.perf_counter() - t0
            )
            observes = [ic.observe for ic in self.inputs]
            observe_keys = [self._observe_key(obs) for obs in observes]

            mutant_items = list(self.mutants.items())
            mutant_names_all = [mname for (mname, _) in mutant_items]
            t0 = time.perf_counter()
            mutant_circuits_all = [
                self._canonicalize_mutant(mqc) for (_, mqc) in mutant_items
            ]
            profile["phases_sec"]["mutant_canonicalize_total"] = float(
                time.perf_counter() - t0
            )

            t0 = time.perf_counter()
            original_program = self._canonicalize_mutant(self.original_circuit)
            profile["phases_sec"]["original_canonicalize_total"] = float(
                time.perf_counter() - t0
            )

            seed_case_bundles = self._build_seed_case_bundles(
                list(range(num_cases)), observe_keys
            )
            mutant_task_bundles = self._build_mutant_task_bundles(
                num_cases=num_cases,
                num_mutants=int(len(mutant_names_all)),
                observe_keys=observe_keys,
            )
            profile["seed_bundle_count"] = int(len(seed_case_bundles))
            profile["mutant_bundle_count"] = int(len(mutant_task_bundles))
            profile["observe_uniform"] = self._uniform_observe_payload()

            seed_records: Optional[List[Optional[Dict[str, Any]]]] = None
            mutant_records: Optional[List[List[Optional[Dict[str, Any]]]]] = None
            if self.store_results_in_memory:
                seed_records = [None] * num_cases
                mutant_records = [
                    [None] * num_mutants for _ in range(num_cases)
                ]
            per_case: List[Dict[str, Any]] = [
                {
                    "case_index": int(t),
                    "mutant_count": num_mutants,
                    "compose_mutants": 0.0,
                    "run_observations": 0.0,
                    "write_results": 0.0,
                    "buffer_results": 0.0,
                    "aer_profile": {},
                }
                for t in range(num_cases)
            ]
            total_seed_compose = 0.0
            total_seed_run = 0.0
            total_mutant_compose = 0.0
            total_mutant_run = 0.0
            stream_write_total = 0.0

            if self.single_seed_exec_mode == "serial":
                for bundle in seed_case_bundles:
                    bundle_out = self._execute_seed_bundle_task(
                        case_indexes=bundle,
                        probe_dec_list=probe_dec_list,
                        original_program=original_program,
                        measure_dec_list=measure_dec_list,
                        observes=observes,
                    )
                    bundle_records: List[Dict[str, Any]] = []
                    for out in bundle_out["items"]:
                        case_index = int(out["case_index"])
                        if seed_records is not None:
                            seed_records[case_index] = out["record"]
                        else:
                            bundle_records.append(out["record"])
                        total_seed_compose += float(out["compose_sec"])
                        total_seed_run += float(out["run_sec"])
                        self._merge_profile(
                            per_case[case_index]["aer_profile"], out["aer_profile"]
                        )
                    if bundle_records:
                        t_write = time.perf_counter()
                        self._write_result_records(bundle_records)
                        self._results_writer.flush()
                        stream_write_total += float(time.perf_counter() - t_write)

                for bundle in mutant_task_bundles:
                    bundle_out = self._execute_mutant_bundle_task(
                        bundle_items=bundle,
                        probe_dec_list=probe_dec_list,
                        measure_dec_list=measure_dec_list,
                        observes=observes,
                        mutant_names_all=mutant_names_all,
                        mutant_circuits_all=mutant_circuits_all,
                    )
                    bundle_records = []
                    for out in bundle_out["items"]:
                        case_index = int(out["case_index"])
                        mutant_start = int(out["mutant_start"])
                        mutant_end = int(out["mutant_end"])
                        if mutant_records is not None:
                            mutant_records[case_index][mutant_start:mutant_end] = out[
                                "records"
                            ]
                        else:
                            bundle_records.extend(out["records"])
                        per_case[case_index]["compose_mutants"] += float(
                            out["compose_sec"]
                        )
                        per_case[case_index]["run_observations"] += float(
                            out["run_sec"]
                        )
                        total_mutant_compose += float(out["compose_sec"])
                        total_mutant_run += float(out["run_sec"])
                        self._merge_profile(
                            per_case[case_index]["aer_profile"], out["aer_profile"]
                        )
                    if bundle_records:
                        t_write = time.perf_counter()
                        self._write_result_records(bundle_records)
                        self._results_writer.flush()
                        stream_write_total += float(time.perf_counter() - t_write)
            else:
                if not self.store_results_in_memory:
                    raise RuntimeError(
                        "streaming writes currently require serial single-seed execution"
                    )
                with ThreadPoolExecutor(
                    max_workers=self.batch_pool_size,
                    thread_name_prefix="qmutest-batch",
                ) as executor:
                    seed_futures = [
                        executor.submit(
                            self._execute_seed_bundle_task,
                            case_indexes=bundle,
                            probe_dec_list=probe_dec_list,
                            original_program=original_program,
                            measure_dec_list=measure_dec_list,
                            observes=observes,
                        )
                        for bundle in seed_case_bundles
                    ]

                    for fut in as_completed(seed_futures):
                        bundle_out = fut.result()
                        for out in bundle_out["items"]:
                            case_index = int(out["case_index"])
                            seed_records[case_index] = out["record"]
                            total_seed_compose += float(out["compose_sec"])
                            total_seed_run += float(out["run_sec"])
                            self._merge_profile(
                                per_case[case_index]["aer_profile"], out["aer_profile"]
                            )

                    mutant_futures = [
                        executor.submit(
                            self._execute_mutant_bundle_task,
                            bundle_items=bundle,
                            probe_dec_list=probe_dec_list,
                            measure_dec_list=measure_dec_list,
                            observes=observes,
                            mutant_names_all=mutant_names_all,
                            mutant_circuits_all=mutant_circuits_all,
                        )
                        for bundle in mutant_task_bundles
                    ]

                    for fut in as_completed(mutant_futures):
                        bundle_out = fut.result()
                        for out in bundle_out["items"]:
                            case_index = int(out["case_index"])
                            mutant_start = int(out["mutant_start"])
                            mutant_end = int(out["mutant_end"])
                            mutant_records[case_index][mutant_start:mutant_end] = out[
                                "records"
                            ]
                            per_case[case_index]["compose_mutants"] += float(
                                out["compose_sec"]
                            )
                            per_case[case_index]["run_observations"] += float(
                                out["run_sec"]
                            )
                            total_mutant_compose += float(out["compose_sec"])
                            total_mutant_run += float(out["run_sec"])
                            self._merge_profile(
                                per_case[case_index]["aer_profile"], out["aer_profile"]
                            )

            if self.store_results_in_memory:
                assert seed_records is not None
                assert mutant_records is not None
                if any(rec is None for rec in seed_records):
                    raise RuntimeError("seed result collection mismatch")
                for case_index, records in enumerate(mutant_records):
                    if any(record is None for record in records):
                        raise RuntimeError(
                            f"mutant result collection mismatch for case {case_index}"
                        )

                t0 = time.perf_counter()
                ordered_records: List[Dict[str, Any]] = [
                    rec for rec in seed_records if rec is not None
                ]
                for case_index in range(num_cases):
                    t_case_buffer = time.perf_counter()
                    ordered_records.extend(
                        rec for rec in mutant_records[case_index] if rec is not None
                    )
                    per_case[case_index]["buffer_results"] = float(
                        time.perf_counter() - t_case_buffer
                    )

                buffer_total = float(time.perf_counter() - t0)

                t0 = time.perf_counter()
                self._write_result_records(ordered_records)
                write_total = float(time.perf_counter() - t0)
            else:
                buffer_total = 0.0
                write_total = float(stream_write_total)

            profile["phases_sec"]["seed_compose_total"] = float(total_seed_compose)
            profile["phases_sec"]["seed_run_total"] = float(total_seed_run)
            profile["phases_sec"]["seed_write_total"] = 0.0
            profile["phases_sec"]["mutant_compose_total"] = float(total_mutant_compose)
            profile["phases_sec"]["mutant_run_total"] = float(total_mutant_run)
            profile["phases_sec"]["buffer_results_total"] = float(buffer_total)
            profile["phases_sec"]["mutant_write_total"] = float(write_total)
            profile["phases_sec"]["total"] = float(time.perf_counter() - total_t0)

            for item in per_case:
                item["write_results"] = float(write_total) / float(max(num_cases, 1))
            profile["per_case_sec"] = per_case

            aer_total: Dict[str, float] = {}
            for item in per_case:
                self._merge_profile(aer_total, item["aer_profile"])
            profile["aer_profile_total_sec"] = aer_total
            profile["status"] = "ok"

            profile_path = self._write_profile(profile)
            dt = profile["phases_sec"]["total"]
            self._rt(f"END   seed={seed_name} status=OK elapsed={self._fmt_sec(dt)}")

            return {
                "total_mutants": len(self.mutants),
                "suite_meta": dict(self._suite_meta),
                "num_tests_effective": int(len(self.inputs)),
                "record_root": self.record_root,
                "seed_dir": str(self._seed_out_dir()) if self._seed_out_dir() else None,
                "seconds": float(dt),
                "profile_path": profile_path,
            }
        except Exception:
            dt = time.perf_counter() - total_t0
            profile["status"] = "error"
            profile["traceback"] = traceback.format_exc()
            profile["phases_sec"]["total"] = float(dt)
            self._write_profile(profile)
            raise
        finally:
            try:
                if hasattr(self, "_cases_writer"):
                    self._cases_writer.close()
                if hasattr(self, "_results_writer"):
                    self._results_writer.close()
            except Exception:
                pass
