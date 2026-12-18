from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from qiskit import QuantumCircuit
import qiskit
from scipy.stats import wilcoxon
from tqdm import tqdm  # Quito 同款 test

from ..observe.spec import ObservationSpec
from .oracle_based_chunk import (
    OracleBasedChunkMutationTester,
)  # 只是复用其 init/log/aer_runner


@dataclass
class QuitoIOCConfig:
    # Suites
    M: int = 20  # number of test suites

    # IC: 默认全计算基底输入（长度 = n_inputs）
    # 这里我们按你黑盒设定：ic = all basis on all qubits
    eps_support: float = 1e-12  # support extraction threshold from seed prob_dict

    # Coverage-driven execution
    shots_per_input: int = 40
    # 若 None：默认 10 * |IC|（模仿 Quito 代码的 default BUDGET）
    # per-input budget: budget_i = budget_total_per_suite // |IC|

    # OPO / stats
    confidence_level: float = 0.01  # alpha
    # Quito 代码用 wilcoxon one-sample signed rank test
    # 我们也用 scipy.stats.wilcoxon
    ic_sample_size: int | None = None  # e.g., 256; None => keep full IC
    ic_sample_seed: int = 0  # reproducible
    # Spec cache
    spec_cache_path: Optional[Path] = None
    force_rebuild_spec: bool = False
    suite_block: int = 4


@dataclass
class QuitoIOSpec:
    """
    由 seed(=original) 生成的 IOC PS：
      - 对每个输入 x，target_y(x) = support(prob_seed(x, ·))
      - 以及 expected_p(x,y)（在 support 内 renormalize，保证 sum_y=1）
    """

    n: int
    ic: List[str]  # list of basis inputs
    target_y_by_x: Dict[str, List[str]]  # deterministic ordering
    p_by_xy: Dict[Tuple[str, str], float]  # expected prob within support
    fingerprint: str

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            "n": int(self.n),
            "ic": list(self.ic),
            "target_y_by_x": {x: list(ys) for x, ys in self.target_y_by_x.items()},
            "p_by_xy": {f"{x}|{y}": float(p) for (x, y), p in self.p_by_xy.items()},
            "fingerprint": str(self.fingerprint),
        }

    @staticmethod
    def from_jsonable(d: Dict[str, Any]) -> "QuitoIOSpec":
        n = int(d["n"])
        ic = list(d["ic"])
        target_y_by_x = {
            str(x): list(map(str, ys)) for x, ys in d["target_y_by_x"].items()
        }
        p_by_xy: Dict[Tuple[str, str], float] = {}
        for k, v in (d.get("p_by_xy") or {}).items():
            x, y = k.split("|", 1)
            p_by_xy[(str(x), str(y))] = float(v)
        fp = str(d.get("fingerprint", ""))
        return QuitoIOSpec(
            n=n, ic=ic, target_y_by_x=target_y_by_x, p_by_xy=p_by_xy, fingerprint=fp
        )


def _stable_hash_str(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


class QuitoIOCBaselineTester(OracleBasedChunkMutationTester):
    """
    Quito IOC baseline tester (black-box variant):
      - IC = all computational basis inputs on n qubits
      - PS derived from seed (original circuit) by statevector prob_dict
      - Each suite g:
          for x in IC:
              repeatedly execute mutant on x in micro-batches
              until covered all target_y(x) OR reach per-input budget
          after finishing IC: compute fre_{x,y}(g)
      - Oracle (OPO): one-sample Wilcoxon test per (x,y) across suites g
        kill if any pvalue < alpha.

    注意：
      - 不做 WOO（wrong output oracle）
      - OPO 只在 suite 全部完成后做（不在 while-loop 做）
    """

    NEEDS_INPUT_PLAN = False

    def __init__(
        self,
        original_circuit: QuantumCircuit,
        mutants: Dict[str, QuantumCircuit],
        num_tests: int,  # 这里可以不用，但 ExperimentRunner 会传
        *,
        seed: Optional[int] = None,
        log_enabled: bool = True,
        chunk_size: int = 32,
        batch_size: int = 32,
        job_timeout_seconds: int = 300,
        optimization_level: int = 0,
        aer_run_option: Optional[Dict[str, Any]] = None,
        quito_cfg: Optional[QuitoIOCConfig] = None,
        **kwargs,
    ):
        super().__init__(
            original_circuit=original_circuit,
            mutants=mutants,
            input_mutator=None,  # type: ignore[arg-type]
            num_tests=num_tests,
            seed=seed,
            log_enabled=log_enabled,
            chunk_size=chunk_size,
            input_plan=None,
            aer_run_option=aer_run_option,
            batch_size=batch_size,
            job_timeout_seconds=job_timeout_seconds,
            optimization_level=optimization_level,
            **kwargs,
        )
        if quito_cfg is None:
            self.cfg = QuitoIOCConfig()
        elif isinstance(quito_cfg, dict):
            self.cfg = QuitoIOCConfig(**quito_cfg)
        else:
            # already a QuitoIOCConfig
            self.cfg = quito_cfg
        self.suite_block = self.cfg.suite_block
        if int(self.cfg.M) <= 0:
            raise ValueError(f"M must be positive, got {self.cfg.M}")
        if float(self.cfg.eps_support) < 0:
            raise ValueError(f"eps_support must be >=0, got {self.cfg.eps_support}")
        if not (0.0 < float(self.cfg.confidence_level) < 1.0):
            raise ValueError(
                f"confidence_level must be in (0,1), got {self.cfg.confidence_level}"
            )

    # -----------------------
    # Helpers: bitstrings
    # -----------------------

    @staticmethod
    def _int_to_bitstring(x: int, n: int) -> str:
        return format(int(x), f"0{int(n)}b")

    def _enumerate_all_basis_inputs(self, n: int) -> List[str]:
        return [self._int_to_bitstring(i, n) for i in range(1 << n)]

    def _build_basis_input_circuit(self, n: int, bitstring: str) -> QuantumCircuit:
        if len(bitstring) != n:
            raise ValueError(f"bitstring length {len(bitstring)} != n {n}")
        qc = QuantumCircuit(n, name=f"qc_in_{bitstring}")
        for j, b in enumerate(bitstring):
            if b == "1":
                qc.x(j)
            elif b != "0":
                raise ValueError(f"Invalid bit '{b}' in '{bitstring}'")
        return qc

    @staticmethod
    def _sha256_bytes(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    def _hash_circuit(self, qc: QuantumCircuit) -> str:
        # QPY 优先
        try:
            buf = io.BytesIO()
            qiskit.qpy.dump(qc, buf)  # type: ignore[attr-defined]
            return self._sha256_bytes(buf.getvalue())
        except Exception:
            pass
        # fallback signature
        sig = {
            "num_qubits": int(qc.num_qubits),
            "num_clbits": int(qc.num_clbits),
            "depth": int(qc.depth()),
            "size": int(qc.size()),
            "count_ops": {str(k): int(v) for k, v in qc.count_ops().items()},
        }
        return self._sha256_bytes(json.dumps(sig, sort_keys=True).encode("utf-8"))

    def _compute_spec_fingerprint(self, ic: List[str], eps: float) -> str:
        seed_hash = self._hash_circuit(self.original_circuit)
        ic_hash = self._sha256_bytes(("\n".join(ic)).encode("utf-8"))
        payload = f"seed={seed_hash}|ic={ic_hash}|eps={float(eps):.18e}|n={int(self.num_qubits)}"
        return self._sha256_bytes(payload.encode("utf-8"))

    # Aer outcome key normalize（和你之前那段一致精神）
    def _normalize_outcome_key(self, key: Any, n: int) -> str:
        if n <= 0:
            return ""
        if isinstance(key, int):
            return format(key, f"0{n}b")[-n:]
        s = str(key).strip().replace(" ", "")
        if s.startswith(("0x", "0X")):
            try:
                v = int(s, 16)
                return format(v, f"0{n}b")[-n:]
            except Exception:
                pass
        if s.isdigit():
            try:
                v = int(s, 10)
                return format(v, f"0{n}b")[-n:]
            except Exception:
                pass
        if all(c in "01" for c in s) and len(s) > 0:
            if len(s) < n:
                return s.zfill(n)
            if len(s) > n:
                return s[-n:]
            return s
        return s

    # -----------------------
    # Spec cache IO
    # -----------------------

    def _load_spec_cache(self, path: Path) -> Optional[QuitoIOSpec]:
        try:
            if not path.exists():
                return None
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            spec = QuitoIOSpec.from_jsonable(d)
            if spec.n != self.num_qubits:
                return None
            expected_fp = self._compute_spec_fingerprint(spec.ic, self.cfg.eps_support)
            if str(spec.fingerprint) != str(expected_fp):
                return None
            return spec
        except Exception:
            return None

    def _save_spec_cache(self, path: Path, spec: QuitoIOSpec) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec.to_jsonable(), f, ensure_ascii=False, indent=2)

    # -----------------------
    # Step A: build spec from seed
    # -----------------------

    def _build_spec_from_seed(self) -> QuitoIOSpec:
        n = int(self.num_qubits)
        eps = float(self.cfg.eps_support)

        # ---- full IC, then OPTIONAL sampling (scheme 1: only reduce inputs) ----
        ic_all = self._enumerate_all_basis_inputs(n)

        m = self.cfg.ic_sample_size
        if m is None:
            ic = ic_all
        else:
            m = int(m)
            if m <= 0:
                raise ValueError("cfg.ic_sample_size must be positive or None")
            if m >= len(ic_all):
                ic = ic_all
            else:
                rng = random.Random(int(self.cfg.ic_sample_seed))
                ic = rng.sample(ic_all, k=m)

        # ---- build seed spec only on selected IC ----
        qc_in_list = [self._build_basis_input_circuit(n, x) for x in ic]
        seed_exec = [qc_in.compose(self.original_circuit) for qc_in in qc_in_list]

        obs = ObservationSpec.prob_dict(mode="statevector")
        prob_list = self.aer_runner.run_observations(seed_exec, obs)
        if len(prob_list) != len(ic):
            raise RuntimeError("seed spec build mismatch")

        target_y_by_x: Dict[str, List[str]] = {}
        p_by_xy: Dict[Tuple[str, str], float] = {}

        for x, pd in zip(ic, prob_list):
            if not isinstance(pd, dict):
                raise RuntimeError("seed observation must be prob_dict")

            support_items: List[Tuple[str, float]] = []
            for k, v in pd.items():
                pv = float(v)
                if pv > eps:
                    y = self._normalize_outcome_key(k, n)
                    support_items.append((y, pv))

            support_items.sort(key=lambda t: t[0])
            ys = [y for (y, _) in support_items]

            denom = float(sum(pv for (_, pv) in support_items))
            if denom <= 0.0:
                ys = []
                denom = 1.0

            target_y_by_x[x] = ys
            for y, pv in support_items:
                p_by_xy[(x, y)] = float(pv) / float(denom)

        # fingerprint MUST reflect the effective ic (sampled)
        fp = self._compute_spec_fingerprint(ic, eps)

        return QuitoIOSpec(
            n=n,
            ic=ic,
            target_y_by_x=target_y_by_x,
            p_by_xy=p_by_xy,
            fingerprint=str(fp),
        )

    def _get_or_build_spec(self) -> "QuitoIOSpec":
        spec_cached = getattr(self, "_spec_mem_cache", None)
        if spec_cached is not None:
            return spec_cached

        spec = self._build_spec_from_seed()
        self._spec_mem_cache = spec
        return spec

    # -----------------------
    # Step B: run IOC suites
    # -----------------------

    def run(self) -> Dict[str, Any]:
        spec = self._get_or_build_spec()
        ic = list(spec.ic)
        n = int(spec.n)
        M = int(self.cfg.M)

        if not ic:
            raise ValueError("IC is empty")

        alpha = float(self.cfg.confidence_level)

        # fixed shots per (suite, input)
        shots_fixed = int(self.cfg.shots_per_input)
        if shots_fixed <= 0:
            raise ValueError("shots_per_input must be positive")

        # --------------------------
        # ✅ Mode B: suite_block (you said you’ll wire the interface; we just read attr)
        # --------------------------
        suite_block = int(getattr(self, "suite_block", 1))
        if suite_block <= 0:
            raise ValueError(f"suite_block must be positive, got {suite_block}")

        # --------------------------
        # Flatten pairs list (mark index)
        # pairs[mark] = (x,y) in deterministic order from spec.target_y_by_x
        # --------------------------
        pairs: List[Tuple[str, str]] = []
        idx_by_xy: Dict[str, Dict[str, List[int]]] = {}
        for x in ic:
            ys = spec.target_y_by_x.get(x, [])
            for y in ys:
                idx = len(pairs)
                pairs.append((x, y))
                idx_by_xy.setdefault(x, {}).setdefault(y, []).append(idx)

        P = len(pairs)

        # counts_pairs[mark, g] = suite g 内 (x,y) 出现次数
        counts_pairs = np.zeros((P, M), dtype=np.int64)

        # total_exec_x[x][g] = suite g 内 input x 的执行总 shots
        total_exec_x: Dict[str, np.ndarray] = {
            x: np.zeros(M, dtype=np.int64) for x in ic
        }

        # Prebuild qc_in
        qc_in_map: Dict[str, QuantumCircuit] = {
            x: self._build_basis_input_circuit(n, x) for x in ic
        }

        # Transpile cache: (input_x, mutant_name) -> transpiled circuit (with measure_all)
        transpiled_cache: Dict[Tuple[str, str], QuantumCircuit] = {}

        ICN = len(ic)

        # Logging header
        self._log(
            {
                "event": "tester_start",
                "tester": type(self).__name__,
                "baseline": "quito_ioc_full_rewrite",
                "mode": "IOC",
                "num_qubits": int(self.num_qubits),
                "total_mutants": int(len(self.mutants)),
                "M_suites": int(M),
                "IC_size": int(ICN),
                "pairs_size": int(P),
                "eps_support": float(self.cfg.eps_support),
                "shots_per_input": int(shots_fixed),
                "confidence_level": float(alpha),
                "suite_block": int(suite_block),
                "exec": "aer_counts_shots_quito + statevector_seed_spec",
                "ic_sample_size": (
                    None
                    if self.cfg.ic_sample_size is None
                    else int(self.cfg.ic_sample_size)
                ),
                "ic_sample_seed": int(self.cfg.ic_sample_seed),
            }
        )

        per_mutant: Dict[str, Any] = {
            name: {
                "killed": False,
                "first_kill_at": None,
                "first_kill_oracle": None,
                "suites_done": 0,
            }
            for name in self.mutants.keys()
        }

        # ---- main loop over mutants (your desired structure) ----
        for m_idx, (mname, mqc) in enumerate(self.mutants.items()):
            self._log({"event": "mutant_start", "mutant": mname, "index": int(m_idx)})

            # reset per mutant accumulators
            counts_pairs[:, :] = 0
            for x in ic:
                total_exec_x[x][:] = 0

            # --------------------------
            # ✅ Mode B: suites in blocks
            # Each block does ONE backend.run for gb*sized(IC) circuits
            # --------------------------
            for g0 in tqdm(range(0, M, suite_block)):
                gb = min(int(suite_block), int(M - g0))
                if gb <= 0:
                    continue

                # Build flat circuits:
                # flat index t = gg * ICN + ix
                flat_circuits: List[QuantumCircuit] = []
                for gg in range(gb):
                    for x in ic:
                        # qc_measure=None by design; observer inserts measurement
                        flat_circuits.append(qc_in_map[x].compose(mqc))

                # Run once for this suite block
                # key_fn maps global index -> (input_x, mutant_name) for transpile cache
                counts_flat = self.aer_runner.run_counts_shots_quito(
                    flat_circuits,
                    shots=shots_fixed,
                    transpiled_cache=transpiled_cache,
                    key_fn=lambda gi, qc, _ic=ic, _m=mname: (_ic[gi % len(_ic)], _m),
                )

                if len(counts_flat) != len(flat_circuits):
                    raise RuntimeError(
                        f"counts_flat length mismatch: got {len(counts_flat)} vs {len(flat_circuits)}"
                    )

                # Write back into counts_pairs[:, g] and total_exec_x[x][g]
                for t, counts in enumerate(counts_flat):
                    gg = t // ICN
                    ix = t % ICN
                    g = int(g0 + gg)
                    x = ic[ix]

                    total_exec_x[x][g] += int(shots_fixed)

                    target_set = set(spec.target_y_by_x.get(x, []))
                    if not target_set:
                        continue

                    for raw_k, c in (counts or {}).items():
                        y = self._normalize_outcome_key(raw_k, n)
                        if y not in target_set:
                            continue
                        marks = idx_by_xy.get(x, {}).get(y, [])
                        if not marks:
                            continue
                        inc = int(c)
                        for mark in marks:
                            counts_pairs[mark, g] += inc

                per_mutant[mname]["suites_done"] = int(g0 + gb)

            # ---- suites done: compute fre and OPO (Wilcoxon) ----
            # fre[mark, g] = counts_pairs[mark,g] / total_exec_x[x,g]
            fre = np.zeros((P, M), dtype=float)
            for mark, (x, y) in enumerate(pairs):
                denom_vec = total_exec_x[x].astype(float)  # shape (M,)
                num_vec = counts_pairs[mark].astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    fre[mark] = np.where(denom_vec > 0.0, num_vec / denom_vec, np.nan)

            # expected p per pair
            p_exp = np.array(
                [float(spec.p_by_xy.get((x, y), 0.0)) for (x, y) in pairs], dtype=float
            )

            # No early-stop: evaluate all marks, collect failing pairs
            failed_pairs: List[Dict[str, Any]] = []
            min_pvalue: float = 1.0

            for mark in range(P):
                obs = fre[mark]
                exp = float(p_exp[mark])

                # If any suite missing denom => NaN; skip this mark (not enough data)
                if np.isnan(obs).any():
                    continue

                # If obs is constant AND equals expected exactly, Wilcoxon is unnecessary (and can error)
                # (exact equals is common when exp is 0/1 and all suites match)
                if bool(np.allclose(obs, exp, rtol=0.0, atol=0.0)):
                    continue

                try:
                    res = wilcoxon(obs, correction=True, y=np.repeat(exp, M))
                    pv = float(res.pvalue)
                except Exception:
                    # degenerate cases: all differences zero / insufficient variation / etc.
                    continue

                if pv >= 0.0 and pv < min_pvalue:
                    min_pvalue = pv

                if pv >= 0.0 and pv < alpha:
                    x, y = pairs[mark]
                    failed_pairs.append(
                        {"x": x, "y": y, "pvalue": pv, "p_exp": float(exp)}
                    )

            killed = len(failed_pairs) > 0

            oracle_out = {
                "type": "quito_ioc_opo_wilcoxon",
                "killed": bool(killed),
                "confidence_level": float(alpha),
                "M": int(M),
                "IC_size": int(ICN),
                "shots_per_input": int(shots_fixed),
                "pairs_size": int(P),
                "failed_pairs_cnt": int(len(failed_pairs)),
                "failed_pairs": failed_pairs,  # no early-stop, keep all
                "min_pvalue": float(min_pvalue if min_pvalue <= 1.0 else 1.0),
            }

            per_mutant[mname]["killed"] = bool(killed)
            per_mutant[mname]["first_kill_at"] = 0 if killed else None
            per_mutant[mname]["first_kill_oracle"] = oracle_out if killed else None

            self._log({"event": "mutant_end", "mutant": mname, "oracle": oracle_out})

        killed_cnt = sum(1 for v in per_mutant.values() if v["killed"])
        total = len(per_mutant)

        self._log(
            {
                "event": "tester_end",
                "killed_mutants": int(killed_cnt),
                "total_mutants": int(total),
            }
        )

        return {
            "total_mutants": int(total),
            "killed_mutants": int(killed_cnt),
            "kill_rate": float(killed_cnt) / float(total) if total else 0.0,
            "per_mutant": per_mutant,
            "plan_meta": {
                "type": "quito_ioc_full_rewrite",
                "M": int(M),
                "IC_size": int(ICN),
                "shots_per_input": int(shots_fixed),
                "suite_block": int(suite_block),
                "eps_support": float(self.cfg.eps_support),
                "spec_fingerprint": str(spec.fingerprint),
            },
        }
