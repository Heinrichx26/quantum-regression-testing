from __future__ import annotations

from typing import Dict, Iterable, Tuple, Optional
import numpy as np


def jsd_from_vectors(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Jensen–Shannon divergence (base-2) for probability vectors.
    Robust to zero entries via eps clipping.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)

    p = p / float(p.sum())
    q = q / float(q.sum())
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * np.log2(a / b)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def align_prob_dicts(
    a: Dict[str, float],
    b: Dict[str, float],
    *,
    keys: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Align two sparse distributions (bitstring -> prob) into vectors.
    Returns (av, bv, keys_list).

    - negative probs are clipped to 0
    - if sum is 0, fall back to uniform over the aligned support
    """
    if keys is None:
        keys_set = set(a.keys()) | set(b.keys())
        keys_list = list(keys_set)
    else:
        keys_list = list(keys)

    if not keys_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), []

    av = np.array([max(float(a.get(k, 0.0)), 0.0) for k in keys_list], dtype=np.float64)
    bv = np.array([max(float(b.get(k, 0.0)), 0.0) for k in keys_list], dtype=np.float64)

    sa = float(av.sum())
    sb = float(bv.sum())
    if sa <= 0:
        av[:] = 1.0 / len(av)
    else:
        av /= sa
    if sb <= 0:
        bv[:] = 1.0 / len(bv)
    else:
        bv /= sb

    return av, bv, keys_list


def jsd_from_prob_dicts(
    a: Dict[str, float],
    b: Dict[str, float],
    *,
    eps: float = 1e-12,
) -> float:
    """
    JSD (base-2) between two sparse prob dicts (bitstring -> prob),
    aligning on union support.
    """
    av, bv, keys_list = align_prob_dicts(a, b)
    if len(keys_list) == 0:
        return 0.0
    return jsd_from_vectors(av, bv, eps=eps)
