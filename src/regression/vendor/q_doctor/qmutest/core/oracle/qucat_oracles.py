from __future__ import annotations

from typing import Any, Dict, List

from ..types import OracleFn
from typing import Tuple, Optional
from scipy.stats import chisquare


def uof_then_wodf_chi2(
    meta,
    *,
    # ---------- UOF ----------
    eps_support: float = 1e-12,
    tau_unexpected_mass: float = 0.0,
    # ---------- WODF ----------
    alpha: float = 0.01,
    min_expected_count: float = 5.0,
    p_floor: float = 1e-12,
) -> OracleFn:
    """
    QuCAT-style oracle, ref = orig_probs (seed).

    Stage 1 (UOF):
        unexpected_mass = sum_{o: orig_prob(o)<eps} mut_prob(o)
        killed if unexpected_mass > tau_unexpected_mass

    Stage 2 (WODF, only if UOF not killed):
        Pearson chi-square goodness-of-fit
        killed if p_value < alpha

    OracleFn signature:
        oracle(orig_probs, mut_probs) -> dict
    """

    if chisquare is None:
        raise RuntimeError("scipy is required for chi-square test")

    eps_support = float(eps_support)
    tau_unexpected_mass = float(tau_unexpected_mass)
    alpha = float(alpha)
    min_expected_count = float(min_expected_count)
    p_floor = float(p_floor)

    def _extract_counts_prob(x: Dict[str, Any]) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, float]], Optional[int]]:
        """
        Accepts:
        A) packed: {"counts": {...}, "prob": {...}, "shots": N, ...}
        B) counts_dict: {"00": 10, "01": 5}
        C) prob_dict: {"00": 0.5, "01": 0.5}
        Returns: (counts, prob, shots)
        """
        if not isinstance(x, dict):
            return None, None, None

        # A) packed
        if "counts" in x or "prob" in x:
            counts = x.get("counts", None)
            prob = x.get("prob", None)
            shots = x.get("shots", None)

            counts2 = None
            if isinstance(counts, dict):
                try:
                    counts2 = {k: int(v) for k, v in counts.items()}
                except Exception:
                    counts2 = None

            prob2 = None
            if isinstance(prob, dict):
                try:
                    prob2 = {k: float(v) for k, v in prob.items()}
                except Exception:
                    prob2 = None

            shots = int(shots) if isinstance(shots, (int, float)) else (sum(counts2.values()) if counts2 else None)
            return counts2, prob2, shots

        # B/C) plain dict
        if not x:
            return {}, {}, 0

        v = next(iter(x.values()))
        if isinstance(v, int):
            counts = {k: int(vv) for k, vv in x.items()}
            return counts, None, sum(counts.values())
        if isinstance(v, float):
            prob = {k: float(vv) for k, vv in x.items()}
            return None, prob, None

        return None, None, None


    def oracle(
        orig: Dict,
        mut: Dict,
    ) -> Dict[str, Any]:
        # -------------------------------
        # Enforce dual-sampling: both must be counts_dict
        # -------------------------------
        counts_ref, prob_ref, shots_ref = _extract_counts_prob(orig)
        counts_mut, prob_mut, shots_mut = _extract_counts_prob(mut)

        # 强制 dual-sampling：必须都有 counts
        if counts_ref is None or counts_mut is None:
            raise TypeError(
                "uof_then_wodf_chi2 (chisquare) expects shot-sampled observations with 'counts'. "
                "Please set observe.type='counts_dict' (or return packed dict with 'counts')."
            )

        n_ref = int(sum(counts_ref.values()))
        n_obs = int(sum(counts_mut.values()))
        if n_ref <= 0 or n_obs <= 0:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "inconclusive",
                "details": {
                    "reason": "zero_shots",
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                },
            }

        # ref/mut probs (only for UOF + building expected for chisquare)
        p_ref = prob_ref  # sums to 1
        p_mut = prob_mut  # sums to 1

        # ==================================================
        # Stage 1: UOF (probability-based)
        # ==================================================
        unexpected_outputs: List[str] = []
        unexpected_mass = 0.0
        for o, pm in p_mut.items():
            if pm <= 0.0:
                continue
            if p_ref.get(o, 0.0) < eps_support:
                unexpected_outputs.append(o)
                unexpected_mass += pm

        if unexpected_mass > tau_unexpected_mass:
            return {
                "killed": True,
                "score": float(unexpected_mass),
                "metric": "uof_unexpected_mass",
                "details": {
                    "stage": "uof",
                    "unexpected_mass": float(unexpected_mass),
                    "tau_unexpected_mass": float(tau_unexpected_mass),
                    "eps_support": float(eps_support),
                    "unexpected_outputs": unexpected_outputs[:50],
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                    "n": int(getattr(meta, "n", -1)),
                    "k": int(getattr(meta, "k", -1)),
                    "oracle_type": getattr(meta, "oracle_type", ""),
                },
            }

        # ==================================================
        # Stage 2: WODF (chi-square) — chisquare stays
        # ==================================================
        cats = sorted(set(p_ref.keys()) | set(p_mut.keys()))
        if len(cats) < 2:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "wodf_inconclusive",
                "details": {
                    "stage": "wodf",
                    "reason": "degenerate_categories",
                    "num_categories": len(cats),
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                },
            }

        # floor expected probs, renormalize (prevents zeros)
        ref_floor = {o: max(p_ref.get(o, 0.0), p_floor) for o in cats}
        s = float(sum(ref_floor.values()))
        if s <= 0.0:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "wodf_inconclusive",
                "details": {
                    "stage": "wodf",
                    "reason": "zero_expected_mass",
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                },
            }
        ref_floor = {o: float(v) / s for o, v in ref_floor.items()}

        f_obs: List[float] = []
        f_exp: List[float] = []
        f_cats: List[str] = []

        for o in cats:
            exp = ref_floor[o] * float(n_obs)   # expected counts under ref, scaled to mut shots
            if exp < min_expected_count:
                continue
            obs = float(counts_mut.get(o, 0))
            f_obs.append(obs)
            f_exp.append(float(exp))
            f_cats.append(o)

        if len(f_cats) < 2:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "wodf_inconclusive",
                "details": {
                    "stage": "wodf",
                    "reason": "insufficient_expected_count",
                    "min_expected_count": float(min_expected_count),
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                    "num_used_categories": len(f_cats),
                },
            }

        # Enforce SciPy requirement: sum(f_obs) == sum(f_exp)
        so = float(sum(f_obs))
        se = float(sum(f_exp))
        if so <= 0.0 or se <= 0.0:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "wodf_inconclusive",
                "details": {
                    "stage": "wodf",
                    "reason": "zero_mass_after_filter",
                    "sum_obs": float(so),
                    "sum_exp": float(se),
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                    "num_used_categories": len(f_cats),
                },
            }

        scale = so / se
        f_exp = [x * scale for x in f_exp]

        # Avoid tiny floating mismatch tripping SciPy's exact sum check.
        delta = float(so - sum(f_exp))
        if f_exp:
            f_exp[-1] = float(f_exp[-1] + delta)

        try:
            chi2, p_value = chisquare(f_obs, f_exp)
        except ValueError:
            return {
                "killed": False,
                "score": 0.0,
                "metric": "wodf_inconclusive",
                "details": {
                    "stage": "wodf",
                    "reason": "chisquare_invalid",
                    "sum_obs": float(so),
                    "sum_exp": float(sum(f_exp)),
                    "shots_ref": int(n_ref),
                    "shots_mut": int(n_obs),
                    "num_used_categories": len(f_cats),
                },
            }
        killed = bool(p_value < alpha)

        return {
            "killed": killed,
            "score": float(p_value),
            "metric": "wodf_chi2_pvalue",
            "details": {
                "stage": "wodf",
                "alpha": float(alpha),
                "chi2": float(chi2),
                "p_value": float(p_value),
                "shots_ref": int(n_ref),
                "shots_mut": int(n_obs),
                "min_expected_count": float(min_expected_count),
                "p_floor": float(p_floor),
                "num_used_categories": len(f_cats),
                "n": int(getattr(meta, "n", -1)),
                "k": int(getattr(meta, "k", -1)),
                "oracle_type": getattr(meta, "oracle_type", ""),
            },
        }

    return oracle
