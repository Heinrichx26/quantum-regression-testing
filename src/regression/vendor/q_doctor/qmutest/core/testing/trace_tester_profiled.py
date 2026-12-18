from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, List

from .trace_tester import TraceChunkMutationTester


class ProfiledTraceChunkMutationTester(TraceChunkMutationTester):
    """
    Drop-in profiling copy of TraceChunkMutationTester.

    Keeps the current execution behavior unchanged, but records detailed timings
    so we can separate Python-side preparation from Aer/GPU waiting time.
    """

    def _profile_path(self) -> Optional[Path]:
        d = self._seed_out_dir()
        return (d / "profile.json") if d else None

    def _aer_prof_snapshot(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self.aer_runner._prof.items()}

    @staticmethod
    def _aer_prof_delta(
        before: Dict[str, float], after: Dict[str, float]
    ) -> Dict[str, float]:
        keys = set(before) | set(after)
        return {
            k: float(after.get(k, 0.0) - before.get(k, 0.0))
            for k in sorted(keys)
            if abs(after.get(k, 0.0) - before.get(k, 0.0)) > 1e-12
        }

    def _write_profile(self, profile: Dict[str, Any]) -> Optional[str]:
        path = self._profile_path()
        if path is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
        return str(path)

    def run(self) -> Dict[str, Any]:
        profile: Dict[str, Any] = {
            "tester": type(self).__name__,
            "original_circuit": str(self.original_circuit_name),
            "num_qubits": int(self.num_qubits),
            "num_cases": int(len(self.inputs)),
            "num_mutants": int(len(self.mutants)),
            "chunk_size_config": int(self.chunk_size),
            "batch_size_config": int(self.aer_runner.cfg.batch_size),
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
                f"START seed={seed_name} qubits={self.num_qubits} cases={num_cases} mutants={num_mutants} "
                f"chunk_size={self.chunk_size} aer={self.aer_runner.effective_options()}"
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
            mutant_names_all = [mname for (mname, _) in mutant_items]
            mutant_circuits_all = [mqc for (_, mqc) in mutant_items]

            t0 = time.perf_counter()
            mutant_circuits_all = [
                self._canonicalize_mutant(mqc) for mqc in mutant_circuits_all
            ]
            profile["phases_sec"]["mutant_canonicalize_total"] = float(
                time.perf_counter() - t0
            )

            total_case_compose = 0.0
            total_case_run = 0.0
            total_case_write = 0.0

            for t, input_case in enumerate(self.inputs):
                probe_dec = probe_dec_list[t]
                measure_dec = measure_dec_list[t]
                cid = self._case_id(t)

                t_compose = time.perf_counter()
                mutant_exec_circs = [
                    self._compose_exec_circuit(probe_dec, mqc, measure_dec)
                    for mqc in mutant_circuits_all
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
                for mname, obs_mut in zip(mutant_names_all, obs_list):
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

                total_case_compose += compose_sec
                total_case_run += run_sec
                total_case_write += write_sec
                profile["per_case_sec"].append(
                    {
                        "case_index": int(t),
                        "compose_mutants": float(compose_sec),
                        "run_observations": float(run_sec),
                        "write_results": float(write_sec),
                        "aer_profile": aer_delta,
                    }
                )

            profile["phases_sec"]["mutant_compose_total"] = float(total_case_compose)
            profile["phases_sec"]["mutant_run_total"] = float(total_case_run)
            profile["phases_sec"]["mutant_write_total"] = float(total_case_write)
            profile["phases_sec"]["total"] = float(time.perf_counter() - total_t0)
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
        except Exception as exc:
            dt = time.perf_counter() - total_t0
            profile["status"] = "error"
            profile["error"] = str(exc)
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
