from __future__ import annotations

from typing import Any, Dict

from ..types import OracleFn
from .metrics import jsd_from_prob_dicts


def _get_prob_dict(x: Dict[str, Any]) -> Dict[str, float]:
    if not isinstance(x, dict) or not x:
        return {}
    # pack dict
    if "prob" in x and isinstance(x["prob"], dict):
        return {k: float(v) for k, v in x["prob"].items()}
    # already a prob_dict
    return {k: float(v) for k, v in x.items()}


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def jsd_full_distribution(meta, *, tau_jsd: float, eps: float = 1e-12) -> OracleFn:
    """
    JSD over full output distribution (bitstring -> prob), base-2.
    killed if JSD(orig, mut) > tau_jsd

    meta should have at least fields n, k (optional target_bitstring/oracle_type).
    """

    def oracle(orig_obs: Dict[str, float], mut_obs: Dict[str, float]) -> Dict[str, Any]:
        orig_probs = _get_prob_dict(orig_obs)
        mut_probs = _get_prob_dict(mut_obs)
        d = float(jsd_from_prob_dicts(orig_probs, mut_probs, eps=eps))
        killed = bool(d > float(tau_jsd))

        details: Dict[str, Any] = {
            "tau_jsd": float(tau_jsd),
            "n": _safe_int(getattr(meta, "n", -1), -1),
            "k": _safe_int(getattr(meta, "k", -1), -1),
        }
        if hasattr(meta, "target_bitstring"):
            details["target_bitstring"] = getattr(meta, "target_bitstring")
        if hasattr(meta, "oracle_type"):
            details["oracle_type"] = getattr(meta, "oracle_type")

        return {
            "killed": killed,
            "score": float(d),
            "metric": "jsd",
            "details": details,
        }

    return oracle


def peak_drop(meta, *, tau_drop: float) -> OracleFn:
    """
    score = p_seed(target) - p_mut(target)
    killed if score > tau_drop

    meta must have target_bitstring; also uses n/k if present.
    """
    target = getattr(meta, "target_bitstring")

    def _get_prob(dist: Dict[str, float], bitstring: str) -> float:
        return float(dist.get(bitstring, 0.0))

    def oracle(orig_obs: Dict[str, float], mut_obs: Dict[str, float]) -> Dict[str, Any]:
        orig_probs = _get_prob_dict(orig_obs)
        mut_probs = _get_prob_dict(mut_obs)

        p_seed = _get_prob(orig_probs, target)
        p_mut = _get_prob(mut_probs, target)
        score = float(p_seed - p_mut)
        killed = bool(score > float(tau_drop))
        return {
            "killed": killed,
            "score": score,
            "metric": "peak_drop",
            "details": {
                "target": target,
                "p_seed_target": float(p_seed),
                "p_mut_target": float(p_mut),
                "tau_drop": float(tau_drop),
                "k": _safe_int(getattr(meta, "k", -1), -1),
                "n": _safe_int(getattr(meta, "n", -1), -1),
                "oracle_type": getattr(meta, "oracle_type", ""),
            },
        }

    return oracle
