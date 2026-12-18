from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from .mutator.dicke_states_preparation.dicke_prepare import prepare_dicke_state
from qiskit import QuantumCircuit

from ..types import InputCase, InputCaseMetaV1
from ..oracle.measure import MeasureLibrary
from .base import *  # 你新版基类：含 _finalize_case


@dataclass(frozen=True)
class ControlledEntanglerOp:
    gate: str  # "crx" | "cry" | "crz" | "ch"
    control: int
    target: int
    layer: int
    theta: Optional[float] = None


@dataclass
class ConcentratedEntangledProbePayload:
    n: int
    t: int
    thetas: List[float]
    phis: List[float]
    zero_frac: float
    entangle_mode: str
    controlled_gate: str
    entangle_depth: int
    mode1_anchor: Optional[int]
    ent_ops: List[ControlledEntanglerOp]
    rng_seed: int


class ConcentratedEntangledInputMutator(InputMutator):
    """
    Doctor-Q concentrated-entanglement probe.

    The probe first prepares sparse local RY rotations plus optional RZ phase
    rotations, then appends controlled entanglers. Two entanglement templates
    are supported:

    mode1:
      - sample one anchor qubit
      - the anchor is always the control qubit
      - add `entangle_depth` controlled gates from the anchor to targets

    mode2:
      - for each layer, sample one controlled gate family
      - pair qubits until all qubits participate in at least one 2-qubit gate
      - if n is odd, the leftover qubit is paired with a random partner
      - control/target orientation is randomized per pair
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        n_qubits: Optional[int] = None,
        theta_range: Tuple[float, float] = (0.0, math.pi / 2),
        theta_zero_frac: float = 0.5,
        theta_zero_exact: bool = True,
        enable_phase: bool = True,
        phi_range: Tuple[float, float] = (-math.pi, math.pi),
        phase_only_active: bool = True,
        entangle_mode: str = "mode1",
        controlled_gate: str = "mix",
        entangle_depth: int = 0,
        controlled_theta_range: Tuple[float, float] = (0.0, math.pi),
        prefer_active_anchor: bool = False,
        add_barriers: bool = False,
        name_prefix: str = "doctor_q_concentrated",
        **kwargs,
    ):
        super().__init__(seed=seed, n_qubits=n_qubits, **kwargs)

        self.theta_range = (float(theta_range[0]), float(theta_range[1]))
        self.theta_zero_frac = float(theta_zero_frac)
        self.theta_zero_exact = bool(theta_zero_exact)

        self.enable_phase = bool(enable_phase)
        self.phi_range = (float(phi_range[0]), float(phi_range[1]))
        self.phase_only_active = bool(phase_only_active)

        self.entangle_mode = str(entangle_mode).lower()
        self.controlled_gate = str(controlled_gate).lower()
        self.entangle_depth = int(entangle_depth)
        self.controlled_theta_range = (
            float(controlled_theta_range[0]),
            float(controlled_theta_range[1]),
        )
        self.prefer_active_anchor = bool(prefer_active_anchor)

        self.add_barriers = bool(add_barriers)
        self.name_prefix = str(name_prefix)

        self.config_dict.update(
            {
                "theta_range": self.theta_range,
                "theta_zero_frac": self.theta_zero_frac,
                "theta_zero_exact": self.theta_zero_exact,
                "enable_phase": self.enable_phase,
                "phi_range": self.phi_range,
                "phase_only_active": self.phase_only_active,
                "entangle_mode": self.entangle_mode,
                "controlled_gate": self.controlled_gate,
                "entangle_depth": self.entangle_depth,
                "controlled_theta_range": self.controlled_theta_range,
                "prefer_active_anchor": self.prefer_active_anchor,
                "add_barriers": self.add_barriers,
                "name_prefix": self.name_prefix,
            }
        )

    def _sample_theta_vector(self, n: int) -> List[float]:
        lo, hi = self.theta_range
        thetas = [self.rng.uniform(lo, hi) for _ in range(n)]

        frac = min(max(self.theta_zero_frac, 0.0), 1.0)
        if frac <= 0:
            return thetas
        if frac >= 1:
            return [0.0 for _ in range(n)]

        if self.theta_zero_exact:
            k = int(math.floor(n * frac))
            idx = list(range(n))
            self.rng.shuffle(idx)
            for i in idx[:k]:
                thetas[i] = 0.0
        else:
            for i in range(n):
                if self.rng.random() < frac:
                    thetas[i] = 0.0

        return thetas

    def _active_set(self, thetas: Sequence[float]) -> List[int]:
        return [i for i, th in enumerate(thetas) if abs(float(th)) > 1e-12]

    def _sample_phi_vector(self, n: int, active: List[int]) -> List[float]:
        if not self.enable_phase:
            return [0.0 for _ in range(n)]

        lo, hi = self.phi_range
        phis = [0.0 for _ in range(n)]
        for i in range(n):
            if self.phase_only_active and i not in active:
                continue
            phis[i] = self.rng.uniform(lo, hi)
        return phis

    def _pick_gate(self) -> str:
        gate = self.controlled_gate
        if gate == "mix":
            return self.rng.choice(["rx", "ry", "rz", "h"])
        if gate in {"none", "rx", "ry", "rz", "h"}:
            return gate
        raise ValueError(f"Unknown controlled_gate: {gate}")

    def _pick_anchor(self, n: int, active: List[int]) -> int:
        pool = active if (self.prefer_active_anchor and active) else list(range(n))
        return int(self.rng.choice(pool))

    def _sample_theta(self) -> float:
        lo, hi = self.controlled_theta_range
        return float(self.rng.uniform(lo, hi))

    def _append_controlled_gate(
        self,
        qc_in: QuantumCircuit,
        *,
        gate: str,
        control: int,
        target: int,
        layer: int,
        ent_ops: List[ControlledEntanglerOp],
    ) -> None:
        if gate == "rx":
            theta = self._sample_theta()
            qc_in.crx(theta, control, target)
            ent_ops.append(
                ControlledEntanglerOp("crx", control, target, layer, theta)
            )
            return
        if gate == "ry":
            theta = self._sample_theta()
            qc_in.cry(theta, control, target)
            ent_ops.append(
                ControlledEntanglerOp("cry", control, target, layer, theta)
            )
            return
        if gate == "rz":
            theta = self._sample_theta()
            qc_in.crz(theta, control, target)
            ent_ops.append(
                ControlledEntanglerOp("crz", control, target, layer, theta)
            )
            return
        if gate == "h":
            qc_in.ch(control, target)
            ent_ops.append(ControlledEntanglerOp("ch", control, target, layer, None))
            return
        if gate == "none":
            return
        raise ValueError(f"Unknown gate: {gate}")

    def _build_mode1_ops(
        self,
        qc_in: QuantumCircuit,
        *,
        n: int,
        active: List[int],
        ent_ops: List[ControlledEntanglerOp],
    ) -> Optional[int]:
        if n < 2 or self.entangle_depth <= 0:
            return None

        gate = self._pick_gate()
        if gate == "none":
            return None

        anchor = self._pick_anchor(n, active)
        targets = [i for i in range(n) if i != anchor]
        if not targets:
            return anchor

        target_order = list(targets)
        self.rng.shuffle(target_order)
        cursor = 0

        for layer in range(max(0, int(self.entangle_depth))):
            if cursor >= len(target_order):
                target_order = list(targets)
                self.rng.shuffle(target_order)
                cursor = 0
            target = int(target_order[cursor])
            cursor += 1
            op_gate = gate if self.controlled_gate != "mix" else self._pick_gate()
            self._append_controlled_gate(
                qc_in,
                gate=op_gate,
                control=anchor,
                target=target,
                layer=layer,
                ent_ops=ent_ops,
            )

        return anchor

    def _build_mode2_ops(
        self,
        qc_in: QuantumCircuit,
        *,
        n: int,
        ent_ops: List[ControlledEntanglerOp],
    ) -> None:
        if n < 2 or self.entangle_depth <= 0:
            return

        for layer in range(max(0, int(self.entangle_depth))):
            gate = self._pick_gate()
            if gate == "none":
                break

            unused = list(range(n))
            self.rng.shuffle(unused)

            while len(unused) >= 2:
                a = int(unused.pop())
                b = int(unused.pop())
                if self.rng.random() < 0.5:
                    control, target = a, b
                else:
                    control, target = b, a
                self._append_controlled_gate(
                    qc_in,
                    gate=gate,
                    control=control,
                    target=target,
                    layer=layer,
                    ent_ops=ent_ops,
                )

            if unused:
                left = int(unused.pop())
                partner_pool = [i for i in range(n) if i != left]
                partner = int(self.rng.choice(partner_pool))
                if self.rng.random() < 0.5:
                    control, target = left, partner
                else:
                    control, target = partner, left
                self._append_controlled_gate(
                    qc_in,
                    gate=gate,
                    control=control,
                    target=target,
                    layer=layer,
                    ent_ops=ent_ops,
                )

    def _build_probe(self, *, original_circuit, mutant_circuit, t: int):
        n = (
            int(self.n_qubits)
            if self.n_qubits is not None
            else int(original_circuit.num_qubits)
        )

        qc_in = QuantumCircuit(n, name=f"{self.name_prefix}_t{t}")

        thetas = self._sample_theta_vector(n)
        active = self._active_set(thetas)
        for i, th in enumerate(thetas):
            if abs(th) > 1e-12:
                qc_in.ry(th, i)

        phis = self._sample_phi_vector(n, active)
        for i, phi in enumerate(phis):
            if abs(phi) > 1e-12:
                qc_in.rz(phi, i)

        if self.add_barriers:
            qc_in.barrier()

        ent_ops: List[ControlledEntanglerOp] = []
        mode1_anchor: Optional[int] = None

        if self.entangle_mode == "mode1":
            mode1_anchor = self._build_mode1_ops(
                qc_in, n=n, active=active, ent_ops=ent_ops
            )
        elif self.entangle_mode == "mode2":
            self._build_mode2_ops(qc_in, n=n, ent_ops=ent_ops)
        else:
            raise ValueError(f"Unknown entangle_mode: {self.entangle_mode}")

        payload = ConcentratedEntangledProbePayload(
            n=n,
            t=int(t),
            thetas=[float(x) for x in thetas],
            phis=[float(x) for x in phis],
            zero_frac=float(self.theta_zero_frac),
            entangle_mode=self.entangle_mode,
            controlled_gate=self.controlled_gate,
            entangle_depth=int(self.entangle_depth),
            mode1_anchor=mode1_anchor,
            ent_ops=ent_ops,
            rng_seed=self.seed,
        )
        return qc_in, payload

    def _pack_payload(self, payload_obj: Any) -> Dict[str, Any]:
        return asdict(payload_obj)

    def _note(self, payload_obj: Any) -> str:
        return (
            f"RY+RZ sparse({payload_obj.zero_frac:.2f}) + "
            f"{payload_obj.entangle_mode}:{payload_obj.controlled_gate}"
            f"[d={payload_obj.entangle_depth}]"
        )

    def generate(self, original_circuit, mutant_circuit, t: int):
        qc_in, payload = self._build_probe(
            original_circuit=original_circuit,
            mutant_circuit=mutant_circuit,
            t=t,
        )

        n = (
            int(self.n_qubits)
            if self.n_qubits is not None
            else int(original_circuit.num_qubits)
        )
        meta = self._build_inputcase_meta(
            n=n,
            t=int(t),
            qc_in=qc_in,
            payload_obj=payload,
        )
        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload,
            n=n,
            t=int(t),
            meta=meta,
        )

@dataclass
class DickeProbeMeta:
    n: int
    k: int  # weight
    target_weight: int
    head: str = "dicke_state"
    tail: str = "hamming_weight_distribution"
    paired_head_tail: bool = True
    shots: int = 4096
    seed: int = 0
    note: str = ""


class DickeStateInputMutator(InputMutator):
    """
    Probe: Dicke state |D^n_k>.

    Implementation: call package API
        prepare_dicke_state(n, k) -> QuantumCircuit

    The matching Dicke tail is the Hamming-weight POVM. In this codebase that
    tail is implemented as classical post-processing over the observed output
    distribution, for example via ``jsd_hamming_weight``. It is therefore not
    encoded as a quantum ``qc_measure`` basis-rotation circuit.

    No cache:
      - structured generation is deterministic/cheap enough (or managed elsewhere)
      - we keep mutator stateless w.r.t probe circuits
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        shots: int = 4096,
        k_strategy: str = "mid",  # "mid" | "random"
        n_qubits: Optional[int] = None,
        oracle_factories: Optional[Sequence[OracleFactory]] = None,
        oracle_select: str = "first",
        measure_lib: Optional[MeasureLibrary] = None,
        return_counts: bool = True,
        **kwargs,
    ):
        self.shots = int(shots)
        if self.shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}")

        self.k_strategy = str(k_strategy)
        if self.k_strategy not in ("mid", "random"):
            raise ValueError(f"Unknown k_strategy: {self.k_strategy}")

        super().__init__(
            seed=seed,
            n_qubits=n_qubits,
            oracle_factories=oracle_factories,
            oracle_select=oracle_select,
            measure_lib=measure_lib,
            shots=int(self.shots),
            return_counts=bool(return_counts),
            observe_type="prob_dict",
            **kwargs,
        )

        self.rng: random.Random = getattr(self, "rng", random.Random(self.seed))

        if hasattr(self, "config_dict") and isinstance(self.config_dict, dict):
            self.config_dict.update(
                {
                    "shots": self.shots,
                    "k_strategy": self.k_strategy,
                }
            )

    def _build_dicke_probe(self, n: int, k: int) -> QuantumCircuit:
        if prepare_dicke_state is None or not callable(prepare_dicke_state):
            raise RuntimeError(
                "prepare_dicke_state is not bound. "
                "Please import and assign prepare_dicke_state from your package."
            )

        n = int(n)
        k = int(k)
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        if k < 0 or k > n:
            raise ValueError(f"k must satisfy 0<=k<=n, got n={n}, k={k}")

        qc = prepare_dicke_state(n, k)
        # Fully flatten custom Dicke gates (e.g., "(i)") so Aer can assemble.
        try:
            qc = qc.decompose(reps=6)
        except TypeError:
            for _ in range(6):
                qc = qc.decompose()
        qc.name = f"dicke_n{n}_k{k}"
        return qc

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        if self.k_strategy == "random":
            k = self.rng.randint(0, n)
        else:
            k = n // 2

        qc_in = self._build_dicke_probe(n, k)

        payload_obj = DickeProbeMeta(
            n=n,
            k=int(k),
            target_weight=int(k),
            shots=self.shots,
            seed=self.seed + self.rng.randint(0, 10**9),
            note=f"k_strategy={self.k_strategy}",
        )

        meta: InputCaseMetaV1 = {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": getattr(qc_in, "name", None),
            "note": payload_obj.note,
            "payload": {
                "k": int(k),
                "target_weight": int(k),
                "head": "dicke_state",
                "tail": "hamming_weight_distribution",
                "paired_head_tail": True,
            },
        }

        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload_obj,
            n=int(n),
            t=int(t),
            meta=meta,
        )

    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
        *,
        num_cases: int = 20,
    ) -> List[InputCase]:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        m = int(num_cases)
        if m <= 0:
            return []

        # strict bucket over k=0..n, sample without replacement when needed
        all_ks = list(range(n + 1))
        ks = all_ks if m >= n + 1 else self.rng.sample(all_ks, k=m)

        out: List[InputCase] = []
        for idx, k in enumerate(ks):
            t_i = int(t) + idx  # unique per case

            qc_in = self._build_dicke_probe(n, int(k))

            payload_obj = DickeProbeMeta(
                n=n,
                k=int(k),
                target_weight=int(k),
                shots=self.shots,
                seed=self.seed + self.rng.randint(0, 10**9),
                note="bucket_suite",
            )

            meta: InputCaseMetaV1 = {
                "schema_version": 1,
                "generator": type(self).__name__,
                "n": int(n),
                "t": int(t_i),
                "probe_name": getattr(qc_in, "name", None),
                "note": payload_obj.note,
                "payload": {
                    "k": int(k),
                    "target_weight": int(k),
                    "case_index": int(idx),
                    "head": "dicke_state",
                    "tail": "hamming_weight_distribution",
                    "paired_head_tail": True,
                },
            }

            out.append(
                self._finalize_case(
                    qc_in=qc_in,
                    payload_obj=payload_obj,
                    n=int(n),
                    t=int(t_i),
                    meta=meta,
                )
            )

        return out


class DickeNoHeadInputMutator(DickeStateInputMutator):
    """
    Dicke tail-only configuration.

    This variant intentionally removes the Dicke head preparation and keeps
    only the corresponding Hamming-weight tail semantics. The tail is the same
    classical Hamming-weight post-processing used by the full Dicke probe, not
    a separate quantum measurement circuit. It must not be interpreted as a
    paired head-tail probe.
    """

    def _build_identity_probe(self, n: int, k: int) -> QuantumCircuit:
        qc = QuantumCircuit(int(n), name=f"dicke_no_head_n{int(n)}_k{int(k)}")
        return qc

    def generate(
        self, original_circuit: QuantumCircuit, mutant_circuit: QuantumCircuit, t: int
    ) -> InputCase:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        if self.k_strategy == "random":
            k = self.rng.randint(0, n)
        else:
            k = n // 2

        qc_in = self._build_identity_probe(n, k)

        payload_obj = DickeProbeMeta(
            n=n,
            k=int(k),
            target_weight=int(k),
            head="identity",
            tail="hamming_weight_distribution",
            paired_head_tail=False,
            shots=self.shots,
            seed=self.seed + self.rng.randint(0, 10**9),
            note=f"tail_only;k_strategy={self.k_strategy}",
        )

        meta: InputCaseMetaV1 = {
            "schema_version": 1,
            "generator": type(self).__name__,
            "n": int(n),
            "t": int(t),
            "probe_name": getattr(qc_in, "name", None),
            "note": payload_obj.note,
            "payload": {
                "k": int(k),
                "target_weight": int(k),
                "head": "identity",
                "tail": "hamming_weight_distribution",
                "paired_head_tail": False,
                "variant": "no_head_tail_only",
            },
        }

        return self._finalize_case(
            qc_in=qc_in,
            payload_obj=payload_obj,
            n=int(n),
            t=int(t),
            meta=meta,
        )

    def generate_suite(
        self,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        t: int,
        *,
        num_cases: int = 20,
    ) -> List[InputCase]:
        n = int(original_circuit.num_qubits)
        if n <= 0:
            raise ValueError(f"num_qubits must be positive, got {n}")

        m = int(num_cases)
        if m <= 0:
            return []

        all_ks = list(range(n + 1))
        ks = all_ks if m >= n + 1 else self.rng.sample(all_ks, k=m)

        out: List[InputCase] = []
        for idx, k in enumerate(ks):
            t_i = int(t) + idx

            qc_in = self._build_identity_probe(n, int(k))
            payload_obj = DickeProbeMeta(
                n=n,
                k=int(k),
                target_weight=int(k),
                head="identity",
                tail="hamming_weight_distribution",
                paired_head_tail=False,
                shots=self.shots,
                seed=self.seed + self.rng.randint(0, 10**9),
                note="tail_only_bucket_suite",
            )

            meta: InputCaseMetaV1 = {
                "schema_version": 1,
                "generator": type(self).__name__,
                "n": int(n),
                "t": int(t_i),
                "probe_name": getattr(qc_in, "name", None),
                "note": payload_obj.note,
                "payload": {
                    "k": int(k),
                    "target_weight": int(k),
                    "case_index": int(idx),
                    "head": "identity",
                    "tail": "hamming_weight_distribution",
                    "paired_head_tail": False,
                    "variant": "no_head_tail_only",
                },
            }

            out.append(
                self._finalize_case(
                    qc_in=qc_in,
                    payload_obj=payload_obj,
                    n=int(n),
                    t=int(t_i),
                    meta=meta,
                )
            )

        return out
