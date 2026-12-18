# qmutest/core/inputs/qops_psfam.py
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit

from .base import InputMutator
from ..types import InputCase, OracleFn
from ..observe.spec import ObservationSpec

# pip install psfam
from psfam.pauli_organizer import PauliOrganizer  # type: ignore

from scipy.stats import chisquare  # 需要 scipy

def chisquare_threshold_oracle(meta, *, alpha: float = 0.01, eps: float = 1e-12) -> OracleFn:
    """
    Chi-square test on two empirical distributions.
    Assumes inputs are prob dicts (normalized or not); we will normalize and align bins.
    killed = (pvalue < alpha)
    """
    a = float(alpha)

    def _align_and_scale(p: Dict[str, float], q: Dict[str, float]) -> Tuple[List[float], List[float]]:
        # normalize (defensive)
        sp = float(sum(p.values()))
        sq = float(sum(q.values()))
        if sp > eps:
            p = {k: float(v) / sp for k, v in p.items() if float(v) > 0}
        else:
            p = {}
        if sq > eps:
            q = {k: float(v) / sq for k, v in q.items() if float(v) > 0}
        else:
            q = {}

        keys = sorted(set(p.keys()) | set(q.keys()), key=lambda s: int(str(s), 2))
        obs = [p.get(k, 0.0) for k in keys]
        exp = [q.get(k, 0.0) for k in keys]

        # chisquare wants expected sum == observed sum; both are probs ~1, so ok,
        # but guard zero expected bins: add tiny eps then renormalize to match sum(obs)
        tiny = 1e-12
        exp = [x + tiny for x in exp]
        s_obs = sum(obs)
        s_exp = sum(exp)
        if s_exp > eps:
            exp = [x * (s_obs / s_exp) for x in exp]
        return obs, exp

    def oracle(orig_probs: Dict[str, float], mut_probs: Dict[str, float]) -> Dict[str, Any]:
        obs, exp = _align_and_scale(mut_probs, orig_probs)  # treat mutant as observed, orig as expected
        try:
            stat, pval = chisquare(f_obs=obs, f_exp=exp)
            pval = float(pval)
        except Exception:
            pval = 0.0  # conservative: treat as different

        killed = bool(pval < a)
        return {
            "killed": killed,
            "score": float(pval),
            "metric": "chisquare_pvalue",
            "details": {"alpha": float(a), "pvalue": float(pval)},
        }

    return oracle
# -----------------------------
# Oracle: expectation gap on a Pauli-sum test case (coeff table)
# -----------------------------
def exp_gap_threshold_oracle(meta, *, tau: float, eps: float = 1e-12) -> OracleFn:
    """
    meta expected:
      - n: int
      - coeff: List[float] (len=2^n)
    """
    thr = float(tau)
    n = int(getattr(meta, "n"))
    coeff = list(getattr(meta, "coeff"))

    def _exp_from_prob(prob: Dict[str, float]) -> float:
        s = 0.0
        for b, p in prob.items():
            pb = float(p)
            if pb <= 0.0:
                continue
            idx = int(str(b), 2)
            if 0 <= idx < len(coeff):
                s += pb * float(coeff[idx])
        return float(s)

    def oracle(
        orig_probs: Dict[str, float], mut_probs: Dict[str, float]
    ) -> Dict[str, Any]:
        # normalize defensively
        so = float(sum(orig_probs.values()))
        sm = float(sum(mut_probs.values()))
        if so > eps:
            orig_probs = {
                k: float(v) / so for k, v in orig_probs.items() if float(v) > 0
            }
        if sm > eps:
            mut_probs = {k: float(v) / sm for k, v in mut_probs.items() if float(v) > 0}

        e0 = _exp_from_prob(orig_probs)
        e1 = _exp_from_prob(mut_probs)
        err = abs(e0 - e1)
        killed = bool(err > thr)
        return {
            "killed": killed,
            "score": float(err),
            "metric": "exp_gap",
            "details": {
                "tau": float(thr),
                "err": float(err),
                "exp_seed": float(e0),
                "exp_mut": float(e1),
                "n": int(n),
            },
        }

    return oracle


def combine_oracles(oracle_a: OracleFn, oracle_b: OracleFn, *, mode: str = "either") -> OracleFn:
    """
    mode:
      - either: killed if any killed
      - both  : killed if both killed
    """
    mode = str(mode)

    def oracle(orig_probs: Dict[str, float], mut_probs: Dict[str, float]) -> Dict[str, Any]:
        ra = oracle_a(orig_probs, mut_probs)
        rb = oracle_b(orig_probs, mut_probs)
        if mode == "both":
            killed = bool(ra.get("killed")) and bool(rb.get("killed"))
        else:
            killed = bool(ra.get("killed")) or bool(rb.get("killed"))

        return {
            "killed": killed,
            "score": {"a": ra.get("score"), "b": rb.get("score")},
            "metric": f"combine_{mode}",
            "details": {"a": ra, "b": rb, "mode": mode},
        }

    return oracle

# -----------------------------
# Input mutator: one Hamiltonian (Pauli-sum) == one InputCase
# -----------------------------
@dataclass
class QOPSCaseMeta:
    n: int
    family_index: int
    selected_paulis: List[str]
    weights: Dict[str, float]
    coeff: List[float]
    seed: int
    note: str = ""


class QOPSPsfamHamiltonianMutator(InputMutator):
    """
    Align with paper-style "one test case = one Pauli-sum over a commuting family".

    - qc_in: |0...0> (empty circuit)
    - qc_measure: family rotation (Clifford) from psfam.family.apply_to_circuit
    - observe: prob_dict (shots or statevector)
    - oracle: expectation-gap threshold on the induced coeff table
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        n_qubits: Optional[int] = None,
        # suite sampling
        family_select: str = "cycle",  # first | cycle | random | random_balanced
        # Hamiltonian sampling inside a family
        min_terms: int = 2,
        max_terms: Optional[int] = None,  # if None: up to (len(fam)-1)
        weight_mode: str = "uniform01",  # uniform01 | rademacher | normal
        oracle_mode: str = "exp",   # exp | chisq | either | both
        alpha: float = 0.01,
        max_resample: int = 5,
        # observation
        use_sampling: bool = True,
        shots: int = 4000,
        return_counts: bool = False,
        profile_psfam: bool = False,
        # oracle threshold
        tau: float = 0.05,
        **kwargs,
    ):
        super().__init__(
            seed=seed,
            n_qubits=n_qubits,
            shots=int(shots),
            return_counts=bool(return_counts),
            **kwargs,
        )
        self.rng = random.Random(int(seed))

        self.family_select = str(family_select)
        if self.family_select not in ("first", "cycle", "random", "random_balanced"):
            raise ValueError(f"Unknown family_select: {self.family_select}")
        self._fam_cycle = 0
        self._fam_bag: List[int] = []

        self.min_terms = int(min_terms)
        if self.min_terms < 1:
            raise ValueError("min_terms must be >= 1")
        self.max_terms = int(max_terms) if max_terms is not None else None
        self.weight_mode = str(weight_mode)
        if self.weight_mode not in ("uniform01", "rademacher", "normal"):
            raise ValueError(f"Unknown weight_mode: {self.weight_mode}")

        self.use_sampling = bool(use_sampling)
        self.shots = int(shots)
        if self.use_sampling and self.shots <= 0:
            raise ValueError("shots must be > 0 when use_sampling=True")
        self.profile_psfam = bool(profile_psfam)

        self.tau = float(tau)

        self.oracle_mode = str(oracle_mode)
        self.alpha = float(alpha)
        self.max_resample = int(max_resample)

        self._psfam_profile_totals: Dict[str, float] = {}
        self._psfam_profile_counts: Dict[str, int] = {}

        self.config_dict = {
            "type": type(self).__name__,
            "seed": int(self.seed),
            "family_select": self.family_select,
            "min_terms": self.min_terms,
            "max_terms": self.max_terms,
            "weight_mode": self.weight_mode,
            "oracle_mode": self.oracle_mode,
            "alpha": float(self.alpha),
            "max_resample": int(self.max_resample),
            "use_sampling": self.use_sampling,
            "shots": self.shots,
            "return_counts": bool(self.return_counts),
            "profile_psfam": bool(self.profile_psfam),
            "tau": self.tau,
        }

    def _profile_add(self, key: str, dt: float) -> None:
        if not self.profile_psfam:
            return
        self._psfam_profile_totals[key] = float(
            self._psfam_profile_totals.get(key, 0.0) + float(dt)
        )
        self._psfam_profile_counts[key] = int(
            self._psfam_profile_counts.get(key, 0) + 1
        )
        stats = {}
        for name, total in self._psfam_profile_totals.items():
            count = int(self._psfam_profile_counts.get(name, 0))
            stats[name] = {
                "total_sec": float(total),
                "count": count,
                "avg_sec": float(total) / float(count) if count else 0.0,
            }
        self.config_dict["psfam_profile"] = stats

    def _build_observe(self) -> ObservationSpec:
        if self.use_sampling:
            return ObservationSpec.prob_dict(
                mode="shots",
                shots=int(self.shots),
                return_counts=bool(self.return_counts),
            )
        return ObservationSpec.prob_dict(mode="statevector")

    def _pick_family_index(self, n_fams: int) -> int:
        if n_fams <= 0:
            raise ValueError("No families available")
        if n_fams == 1:
            return 0
        if self.family_select == "first":
            return 0
        if self.family_select == "cycle":
            idx = self._fam_cycle % n_fams
            self._fam_cycle += 1
            return idx
        if self.family_select == "random":
            return self.rng.randrange(0, n_fams)
        if self.family_select == "random_balanced":
            if not self._fam_bag:
                self._fam_bag = list(range(n_fams))
                self.rng.shuffle(self._fam_bag)
            return self._fam_bag.pop()
        raise ValueError(f"Unknown family_select: {self.family_select}")

    def _sample_weights(self, paulis: List[str]) -> Dict[str, float]:
        if self.weight_mode == "uniform01":
            return {p: self.rng.random() for p in paulis}
        if self.weight_mode == "rademacher":
            return {p: (1.0 if self.rng.random() < 0.5 else -1.0) for p in paulis}

        # normal
        # Box-Muller
        def gauss() -> float:
            u1 = max(self.rng.random(), 1e-12)
            u2 = self.rng.random()
            import math

            return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

        return {p: float(gauss()) for p in paulis}

    @staticmethod
    def _qc_zero(n: int) -> QuantumCircuit:
        return QuantumCircuit(n, name="qops_in_zeros")

    @staticmethod
    def _qc_family_rotation(n: int, fam) -> QuantumCircuit:
        qc = QuantumCircuit(n, name="qops_family_rot")
        fam.apply_to_circuit(qc)
        return qc

    def _build_case(
        self,
        *,
        n: int,
        fam_index: int,
        fam,
        t: int,
        test_seed: int,
    ) -> InputCase:
        case_profile: Dict[str, float] = {}
        t_case0 = time.perf_counter()

        # candidate Pauli strings in this family (strings like "IY...X")
        cand: List[str] = list(fam.to_string())
        if len(cand) < 2:
            raise RuntimeError("family.to_string() too small")

        # choose number of terms
        hi = len(cand) - 1  # avoid degenerate “all terms” edge; keep as in their script
        if self.max_terms is not None:
            hi = min(hi, int(self.max_terms))
        lo = min(int(self.min_terms), hi)
        if lo < 1:
            lo = 1
        k = self.rng.randint(lo, hi)

        chosen = self.rng.sample(cand, k=k)
        weights = self._sample_weights(chosen)

        # build coeff table via psfam
        t0 = time.perf_counter()
        PO = PauliOrganizer(n)
        case_profile["pauli_organizer_init_sec"] = float(time.perf_counter() - t0)
        self._profile_add("pauli_organizer_init_sec", case_profile["pauli_organizer_init_sec"])

        t0 = time.perf_counter()
        for p, w in weights.items():
            PO.input_pauli_decomp(p, float(w))
        case_profile["input_pauli_decomp_sec"] = float(time.perf_counter() - t0)
        self._profile_add("input_pauli_decomp_sec", case_profile["input_pauli_decomp_sec"])

        t0 = time.perf_counter()
        fams = PO.calc_coefficients()
        case_profile["calc_coefficients_sec"] = float(time.perf_counter() - t0)
        self._profile_add("calc_coefficients_sec", case_profile["calc_coefficients_sec"])

        coeff = list(fams[fam_index].get_coefficients())
        if not isinstance(coeff, list) or len(coeff) != (1 << n):
            raise RuntimeError("psfam coeff invalid")

        qc_in = self._qc_zero(n)
        t0 = time.perf_counter()
        qc_measure = self._qc_family_rotation(n, fam)
        case_profile["family_rotation_sec"] = float(time.perf_counter() - t0)
        self._profile_add("family_rotation_sec", case_profile["family_rotation_sec"])

        meta_obj = QOPSCaseMeta(
            n=n,
            family_index=int(fam_index),
            selected_paulis=chosen,
            weights=weights,
            coeff=coeff,
            seed=int(test_seed),
            note="qops_psfam_hamiltonian_case",
        )

        oracle_exp = exp_gap_threshold_oracle(meta_obj, tau=float(self.tau))
        oracle_chi = chisquare_threshold_oracle(meta_obj, alpha=float(self.alpha))

        if self.oracle_mode == "exp":
            oracle_fn = oracle_exp
        elif self.oracle_mode == "chisq":
            oracle_fn = oracle_chi
        elif self.oracle_mode == "both":
            oracle_fn = combine_oracles(oracle_exp, oracle_chi, mode="both")
        else:  # either
            oracle_fn = combine_oracles(oracle_exp, oracle_chi, mode="either")
            
        observe = self._build_observe()

        meta: Dict[str, Any] = {
            "type": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "family_index": int(fam_index),
            "num_terms": int(k),
            "selected_paulis": list(chosen),
            "weights": {str(k): float(v) for k, v in weights.items()},
            # Persist the induced coefficient table so trace-based evaluators
            # can recompute qops oracles without depending on the old tester.
            "coeff": [float(x) for x in coeff],
            "oracle_mode": self.oracle_mode,
            "alpha": float(self.alpha),
            "tau": float(self.tau),
            "observe": {"type": observe.type, "options": observe.options or {}},
            **self.config_dict,
        }
        if self.profile_psfam:
            case_profile["build_case_total_sec"] = float(time.perf_counter() - t_case0)
            self._profile_add("build_case_total_sec", case_profile["build_case_total_sec"])
            meta["psfam_profile_sec"] = {
                k: float(v) for k, v in case_profile.items()
            }

        return InputCase(
            qc_in=qc_in,
            qc_measure=qc_measure,
            observe=observe,
            oracle_fn=oracle_fn,
            meta=meta,
        )

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        t0 = time.perf_counter()
        PO = PauliOrganizer(n)
        fams = PO.get_families()
        self._profile_add("get_families_sec", float(time.perf_counter() - t0))
        fam_index = self._pick_family_index(len(fams))
        fam = fams[fam_index]

        test_seed = self.seed + self.rng.randrange(1 << 30)
        return self._build_case(
            n=n, fam_index=fam_index, fam=fam, t=int(t), test_seed=int(test_seed)
        )

    def _pick_family_indices_wo_replacement(self, n_fams: int, k: int) -> List[int]:
        """Pick k distinct family indices (no replacement) according to family_select."""
        if k <= 0:
            return []
        if k >= n_fams:
            return list(range(n_fams))

        if self.family_select == "first":
            return list(range(k))

        if self.family_select == "cycle":
            out: List[int] = []
            start = self._fam_cycle % n_fams
            for i in range(k):
                out.append((start + i) % n_fams)
            self._fam_cycle = (self._fam_cycle + k) % n_fams
            return out

        if self.family_select == "random":
            return self.rng.sample(range(n_fams), k)

        if self.family_select == "random_balanced":
            # use bag, but guarantee uniqueness within this suite
            picked: List[int] = []
            seen = set()
            while len(picked) < k:
                if not self._fam_bag:
                    self._fam_bag = list(range(n_fams))
                    self.rng.shuffle(self._fam_bag)
                idx = self._fam_bag.pop()
                if idx in seen:
                    continue
                seen.add(idx)
                picked.append(idx)
            return picked

        raise ValueError(f"Unknown family_select: {self.family_select}")

    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
        num_cases: int,
    ) -> List[InputCase]:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        t0 = time.perf_counter()
        PO = PauliOrganizer(n)
        fams = PO.get_families()
        self._profile_add("get_families_sec", float(time.perf_counter() - t0))
        n_fams = len(fams)

        k_req = int(num_cases)
        if k_req <= 0 or n_fams == 0:
            return []

        # 你的需求：若 fam 数量 < num_cases，则“全取一次”，剩下的不要了
        k = min(k_req, n_fams)

        fam_indices = self._pick_family_indices_wo_replacement(n_fams, k)

        suite: List[InputCase] = []
        i = 1
        for fam_index in fam_indices:
            i += 1
            print(f"case{i}")
            fam = fams[fam_index]
            test_seed = self.seed + self.rng.randrange(1 << 30)
            suite.append(
                self._build_case(
                    n=n,
                    fam_index=int(fam_index),
                    fam=fam,
                    t=int(t),
                    test_seed=int(test_seed),
                )
            )

        return suite
