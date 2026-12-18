from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional


ObserveType = Literal["prob_dict", "statevector", "density_matrix", "custom"]


@dataclass(frozen=True)
class ObservationSpec:
    """
    Describes what observation the execution layer should return.

    For now we only implement:
      - type="prob_dict": exact probabilities dict (bitstring -> prob)

    Future extensions:
      - statevector: return Statevector amplitudes
      - density_matrix: return DensityMatrix
      - custom: arbitrary payloads
    """

    type: ObserveType = "prob_dict"
    options: Dict[str, Any] | None = None  # optional extra settings

    @staticmethod
    def prob_dict(mode: str = "statevector", **kwargs) -> "ObservationSpec":
        opts = {"mode": mode}
        opts.update(kwargs)
        return ObservationSpec(type="prob_dict", options=opts)

    @staticmethod
    def statevector(**options: Any) -> "ObservationSpec":
        return ObservationSpec(
            type="statevector", options=dict(options) if options else {}
        )

    @staticmethod
    def density_matrix(**options: Any) -> "ObservationSpec":
        return ObservationSpec(
            type="density_matrix", options=dict(options) if options else {}
        )

    @staticmethod
    def prob_dict_shots(shots: int = 4096) -> "ObservationSpec":
        return ObservationSpec.prob_dict(mode="shots", shots=int(shots))
