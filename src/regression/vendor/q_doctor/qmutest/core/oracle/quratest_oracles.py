# qmutest/core/oracle/quratest_oracles.py
from __future__ import annotations

from typing import Any, Dict

from ..types import OracleFn


def linf_full_distribution(meta: Any, *, tau_linf: float) -> OracleFn:
    """
    QuArTest-style oracle: L_infinity distance between two output distributions.

    Given prob_dicts p, q (bitstring->prob),
      Linf = max_x |p(x) - q(x)|
    kill if Linf > tau_linf

    Works for both full distributions and sparse dicts (missing keys treated as 0).
    """

    def oracle(
        orig_probs: Dict[str, float], mut_probs: Dict[str, float]
    ) -> Dict[str, Any]:
        keys = set(orig_probs.keys()) | set(mut_probs.keys())
        m = 0.0
        argmax = None
        for k in keys:
            d = abs(float(orig_probs.get(k, 0.0)) - float(mut_probs.get(k, 0.0)))
            if d > m:
                m = d
                argmax = k

        killed = bool(m > float(tau_linf))
        details: Dict[str, Any] = {
            "tau_linf": float(tau_linf),
            "linf_argmax": argmax,
        }
        # optional meta fields (best-effort)
        for fld in ("n", "k", "w", "oracle_type", "note"):
            if hasattr(meta, fld):
                details[fld] = getattr(meta, fld)

        return {
            "killed": killed,
            "score": float(m),
            "metric": "linf",
            "details": details,
        }

    return oracle
