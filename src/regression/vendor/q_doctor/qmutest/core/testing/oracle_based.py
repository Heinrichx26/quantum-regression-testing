from __future__ import annotations

import json
from typing import Any, Dict, Optional

from qiskit import QuantumCircuit

from ..types import InputCase
from .tester_base import MutationTester
from .sim_backend import statevector_prob_dict


class OracleBasedMutationTester(MutationTester):
    """
    - 每个 mutant 跑 num_tests 次
    - 每次由 input_mutator 生成 (qc_in, oracle_fn, meta)
    - 执行：qc_in.compose(U)
    - 分布比较：oracle_fn(p_ref, p_mut) -> Dict[str, Any]
    - early-stop：killed 就 break
    - 日志：jsonlines（每行一个 dict）
    """

    def __init__(
        self,
        original_circuit: QuantumCircuit,
        mutants: Dict[str, QuantumCircuit],
        input_mutator,
        num_tests: int,
        seed: Optional[int] = None,
        log_enabled: bool = True,
        original_circuit_name: str = "original",
    ):
        super().__init__(
            original_circuit,
            original_circuit_name,
            mutants,
            input_mutator,
            num_tests,
            seed,
            log_enabled,
        )

    def _log(self, obj: Dict[str, Any]):
        if not self.log_enabled or not self.log_file:
            return
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _run_one(self, qc_in: QuantumCircuit, U: QuantumCircuit) -> Dict[str, float]:
        qc = qc_in.compose(U)
        return statevector_prob_dict(qc)

    def run(self) -> Dict[str, Any]:
        killed_cnt = 0
        per_mutant: Dict[str, Any] = {}

        for mname, mqc in self.mutants.items():
            killed_flag = False
            first_kill_at: Optional[int] = None
            first_kill_record: Optional[Dict[str, Any]] = None

            for t in range(self.num_tests):
                case: InputCase = self.input_mutator.generate(
                    self.original_circuit, mqc, t
                )

                p_ref = self._run_one(case.qc_in, self.original_circuit)
                p_mut = self._run_one(case.qc_in, mqc)

                oracle_out = case.oracle_fn(p_ref, p_mut)
                is_killed = bool(oracle_out.get("killed", False))

                record = {
                    "mutant": mname,
                    "t": int(t),
                    "killed": is_killed,
                    "meta": case.meta,
                    "oracle": oracle_out,
                }
                self._log(record)

                if is_killed:
                    killed_flag = True
                    first_kill_at = int(t)
                    first_kill_record = record
                    break

            per_mutant[mname] = {
                "killed": killed_flag,
                "first_kill_at": first_kill_at,
                # 这里把首次 kill 的 oracle 信息保留一份，方便你后面做分析
                "first_kill_oracle": (
                    first_kill_record.get("oracle") if first_kill_record else None
                ),
            }
            if killed_flag:
                killed_cnt += 1

        total = len(self.mutants)
        return {
            "total_mutants": total,
            "killed_mutants": killed_cnt,
            "kill_rate": float(killed_cnt) / float(total) if total else 0.0,
            "per_mutant": per_mutant,
        }
