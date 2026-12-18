from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from ..types import OracleFn
from .metrics import jsd_from_vectors


def _hamming_weight(bitstring: str) -> int:
    return bitstring.count("1")


def _probs_to_weight_dist(probs: Dict[str, float], n: int) -> np.ndarray:
    hist = np.zeros(n + 1, dtype=np.float64)
    for b, p in probs.items():
        hist[_hamming_weight(b)] += float(p)
    s = float(hist.sum())
    if s > 0:
        hist /= s
    return hist


def _get_prob_dict(x: Dict[str, Any]) -> Dict[str, float]:
    if not isinstance(x, dict) or not x:
        return {}
    # pack dict
    if "prob" in x and isinstance(x["prob"], dict):
        return {k: float(v) for k, v in x["prob"].items()}
    # already a prob_dict
    return {k: float(v) for k, v in x.items()}


def jsd_hamming_weight(meta, *, threshold_jsd: float, eps: float = 1e-12) -> OracleFn:
    """
    Oracle on Hamming-weight distribution with JSD (base-2).
    killed if jsd_weight > threshold_jsd

    meta expected:
      - n: int
      - (optional) target_weight: int
      - (optional) use_sampling: bool
      - (optional) shots: int
      - (optional) seed: int
    """
    n = int(getattr(meta, "n"))
    thr = float(threshold_jsd)

    use_sampling = bool(getattr(meta, "use_sampling", False))
    shots = int(getattr(meta, "shots", 4096))
    seed = int(getattr(meta, "seed", 1234))
    rng = np.random.default_rng(seed)

    target_w: Optional[int] = getattr(meta, "target_weight", None)
    if target_w is not None:
        target_w = int(target_w)

    def oracle(
        orig_probs: Dict[str, float], mut_probs: Dict[str, float]
    ) -> Dict[str, Any]:
        p = _probs_to_weight_dist(_get_prob_dict(orig_probs), n)
        q = _probs_to_weight_dist(_get_prob_dict(mut_probs), n)

        d = float(jsd_from_vectors(p, q, eps=eps))
        killed = bool(d > thr)

        details: Dict[str, Any] = {
            "threshold_jsd": float(thr),
            "jsd": float(d),
            "n": int(n),
            "p_weight": p.tolist(),
            "q_weight": q.tolist(),
            "use_sampling": bool(use_sampling),
            "shots": int(shots),
        }
        if target_w is not None:
            details["target_weight"] = int(target_w)
            details["stay_seed"] = float(p[target_w])
            details["stay_mut"] = float(q[target_w])

        return {
            "killed": killed,
            "score": float(d),
            "metric": "jsd_weight",
            "details": details,
        }

    return oracle
