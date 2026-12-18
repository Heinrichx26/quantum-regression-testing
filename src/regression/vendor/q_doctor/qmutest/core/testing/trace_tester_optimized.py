from __future__ import annotations

import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from qiskit import QuantumCircuit

from .trace_tester_profiled import ProfiledTraceChunkMutationTester


class OptimizedTraceChunkMutationTester(ProfiledTraceChunkMutationTester):
    """
    Optimized copy of TraceChunkMutationTester.

    Changes relative to the current TraceChunkMutationTester:
      - honor chunk_size during mutant execution
      - lazily canonicalize mutants per chunk and cache by mutant name

    The circuit semantics stay the same because we still canonicalize probe,
    measure, and mutant circuits separately before compose.
    """

    def __init__(
        self,
        *args,
        cache_canonicalized_mutants: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cache_canonicalized_mutants = bool(cache_canonicalized_mutants)
        self._canonicalized_mutants_cache: Dict[str, QuantumCircuit] = {}

    @staticmethod
    def _chunk_items(
        items: List[Tuple[str, QuantumCircuit]], chunk_size: int
    ) -> List[List[Tuple[str, QuantumCircuit]]]:
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    def _canonicalize_mutant_chunk(
        self, chunk: List[Tuple[str, QuantumCircuit]]
    ) -> Tuple[List[str], List[QuantumCircuit], Dict[str, int], float]:
        t0 = time.perf_counter()
        names: List[str] = []
        circuits: List[QuantumCircuit] = []
        cache_hits = 0
        cache_misses = 0

        for mname, mqc in chunk:
            names.append(mname)
            cached = self._canonicalized_mutants_cache.get(mname)
            if cached is None:
                cached = self._canonicalize_mutant(mqc)
                cache_misses += 1
                if self.cache_canonicalized_mutants:
                    self._canonicalized_mutants_cache[mname] = cached
            else:
                cache_hits += 1
            circuits.append(cached)

        stats = {
            "cache_hits": int(cache_hits),
            "cache_misses": int(cache_misses),
        }
        return names, circuits, stats, float(time.perf_counter() - t0)

    def run(self) -> Dict[str, Any]:
        profile: Dict[str, Any] = {
            "tester": type(self).__name__,
            "original_circuit": str(self.original_circuit_name),
            "num_qubits": int(self.num_qubits),
            "num_cases": int(len(self.inputs)),
            "num_mutants": int(len(self.mutants)),
            "chunk_size_config": int(self.chunk_size),
            "batch_size_config": int(self.aer_runner.cfg.batch_size),
            "cache_canonicalized_mutants": bool(self.cache_canonicalized_mutants),
            "aer_options_effective": self.aer_runner.effective_options(),
            "phases_sec": {},
            "per_case_sec": [],
            "aer_profile_total_sec": {},
            "status": "running",
        }
        total_t0 = time.perf_counter()

        try:
            seed_name = str(self.original_circuit_name)

            self._rt(
                f"START seed={seed_name} qubits={self.num_qubits} cases={len(self.inputs)} "
                f"mutants={len(self.mutants)} chunk_size={self.chunk_size} "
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
                    "chunk_size": int(self.chunk_size),
                    "num_tests_effective": 0,
                    "record_root": self.record_root,
                    "seed_dir": str(self._seed_out_dir()) if self._seed_out_dir() else None,
                    "seconds": float(dt),
                    "profile_path": profile_path,
                }

            results_path = self._path_results()

            t0 = time.perf_counter()
            probe_dec_list = [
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

            t0 = time.perf_counter()
            seed_circs = [
                self._compose_exec_circuit(
                    probe_dec_list[idx], self.original_circuit, measure_dec_list[idx]
                )
                for idx, _ic in enumerate(self.inputs)
            ]
            profile["phases_sec"]["seed_compose_total"] = float(
                time.perf_counter() - t0
            )

            all_same_observe = all(
                (
                    ic.observe.type == self.inputs[0].observe.type
                    and (ic.observe.options or {}) == (self.inputs[0].observe.options or {})
                )
                for ic in self.inputs
            )

            aer_before = self._aer_prof_snapshot()
            t0 = time.perf_counter()
            if all_same_observe:
                seed_obs_list = self.aer_runner.run_observations(
                    seed_circs, self.inputs[0].observe
                )
            else:
                seed_obs_list = []
                for ic, sc in zip(self.inputs, seed_circs):
                    seed_obs_list.extend(
                        self.aer_runner.run_observations([sc], ic.observe)
                    )
            profile["phases_sec"]["seed_run_total"] = float(time.perf_counter() - t0)
            profile["phases_sec"]["seed_run_aer_total"] = self._aer_prof_delta(
                aer_before, self._aer_prof_snapshot()
            )

            if len(seed_obs_list) != len(self.inputs):
                raise RuntimeError("seed precompute mismatch")

            t0 = time.perf_counter()
            for t, obs_ref in enumerate(seed_obs_list):
                cid = self._case_id(t)
                counts = obs_ref.get("counts") if isinstance(obs_ref, dict) else None
                if counts is None:
                    raise RuntimeError(
                        "Expected counts in observation payload, but got none. Ensure return_counts=True."
                    )
                self._append_jsonl(
                    results_path,
                    {
                        "type": "result",
                        "program": {"kind": "seed"},
                        "case_id": cid,
                        "counts": counts,
                    },
                )
            profile["phases_sec"]["seed_write_total"] = float(time.perf_counter() - t0)

            mutant_items = list(self.mutants.items())
            mutant_chunks = self._chunk_items(mutant_items, self.chunk_size)

            total_mutant_canonicalize = 0.0
            total_case_compose = 0.0
            total_case_run = 0.0
            total_case_write = 0.0
            total_cache_hits = 0
            total_cache_misses = 0

            for t, input_case in enumerate(self.inputs):
                probe_dec = probe_dec_list[t]
                measure_dec = measure_dec_list[t]
                cid = self._case_id(t)

                case_canonicalize = 0.0
                case_compose = 0.0
                case_run = 0.0
                case_write = 0.0
                case_cache_hits = 0
                case_cache_misses = 0
                case_aer_total: Dict[str, float] = {}

                for chunk_index, chunk in enumerate(mutant_chunks):
                    (
                        mutant_names,
                        mutant_circuits,
                        cache_stats,
                        canonicalize_sec,
                    ) = self._canonicalize_mutant_chunk(chunk)
                    total_mutant_canonicalize += canonicalize_sec
                    case_canonicalize += canonicalize_sec
                    case_cache_hits += cache_stats["cache_hits"]
                    case_cache_misses += cache_stats["cache_misses"]
                    total_cache_hits += cache_stats["cache_hits"]
                    total_cache_misses += cache_stats["cache_misses"]

                    t_compose = time.perf_counter()
                    mutant_exec_circs = [
                        self._compose_exec_circuit(probe_dec, mqc, measure_dec)
                        for mqc in mutant_circuits
                    ]
                    compose_sec = time.perf_counter() - t_compose

                    aer_before = self._aer_prof_snapshot()
                    t_run = time.perf_counter()
                    obs_list = self.aer_runner.run_observations(
                        mutant_exec_circs, input_case.observe
                    )
                    run_sec = time.perf_counter() - t_run
                    aer_delta = self._aer_prof_delta(
                        aer_before, self._aer_prof_snapshot()
                    )

                    if len(obs_list) != len(mutant_exec_circs):
                        raise RuntimeError(
                            f"Aer batch returned mismatched results: got {len(obs_list)} obs for {len(mutant_exec_circs)} circuits"
                        )

                    t_write = time.perf_counter()
                    for mname, obs_mut in zip(mutant_names, obs_list):
                        counts = obs_mut.get("counts") if isinstance(obs_mut, dict) else None
                        if counts is None:
                            raise RuntimeError(
                                "Expected counts in observation payload, but got none. Ensure return_counts=True."
                            )
                        self._append_jsonl(
                            results_path,
                            {
                                "type": "result",
                                "program": {"kind": "mutant", "name": mname},
                                "case_id": cid,
                                "counts": counts,
                            },
                        )
                    write_sec = time.perf_counter() - t_write

                    case_compose += compose_sec
                    case_run += run_sec
                    case_write += write_sec
                    total_case_compose += compose_sec
                    total_case_run += run_sec
                    total_case_write += write_sec

                    for key, value in aer_delta.items():
                        case_aer_total[key] = case_aer_total.get(key, 0.0) + value

                    if t == 0 and chunk_index == 0:
                        profile["first_chunk_size"] = int(len(chunk))

                profile["per_case_sec"].append(
                    {
                        "case_index": int(t),
                        "chunk_count": int(len(mutant_chunks)),
                        "canonicalize_mutants": float(case_canonicalize),
                        "compose_mutants": float(case_compose),
                        "run_observations": float(case_run),
                        "write_results": float(case_write),
                        "cache_hits": int(case_cache_hits),
                        "cache_misses": int(case_cache_misses),
                        "aer_profile": case_aer_total,
                    }
                )

            profile["phases_sec"]["mutant_canonicalize_total"] = float(
                total_mutant_canonicalize
            )
            profile["phases_sec"]["mutant_compose_total"] = float(total_case_compose)
            profile["phases_sec"]["mutant_run_total"] = float(total_case_run)
            profile["phases_sec"]["mutant_write_total"] = float(total_case_write)
            profile["phases_sec"]["total"] = float(time.perf_counter() - total_t0)
            profile["cache_stats"] = {
                "entries": int(len(self._canonicalized_mutants_cache)),
                "hits": int(total_cache_hits),
                "misses": int(total_cache_misses),
            }
            profile["aer_profile_total_sec"] = self._aer_prof_snapshot()
            profile["status"] = "ok"

            profile_path = self._write_profile(profile)
            dt = profile["phases_sec"]["total"]
            self._rt(f"END   seed={seed_name} status=OK elapsed={self._fmt_sec(dt)}")

            return {
                "total_mutants": len(self.mutants),
                "chunk_size": int(self.chunk_size),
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
            profile["aer_profile_total_sec"] = self._aer_prof_snapshot()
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
