# qusbt_blackbox_ga.py
# ============================================================
# QuSBT (migrated) for black-box setting in your framework
# - seed PS: exact probabilities from statevector (no budget)
# - mutant: shots -> counts dict on computational basis of outputID
# - oracle:
#     UOF: any observed outcome not in seed-derived support -> kill
#     WODF: chi-square goodness-of-fit on HYBRID buckets
#            - head: top q_head probability mass as singletons (if expected>=min_exp)
#            - tail: T1 greedy packing by expected count >= min_exp
# - shots per input: self-consistent iteration:
#     S0 = {p>eps_num}; n=100|S|; prune by expected-count threshold t_count; repeat (<=max_iter)
# - budget: shots only (mutant runs), strict S1 early stop:
#     do not start a planned evaluation block unless budget suffices for the whole block
#
# Notes:
# - This file is self-contained. You can wire it to your AerBatchRunner by providing a
#   CountsRunner implementation (see CountsRunner Protocol and AerCountsRunner example).
# - Bitstring conventions must be consistent across:
#     seed_prob_out(qargs=output_qubits), measurement mapping, and bucket keys.
#   Qiskit's probabilities_dict uses little-endian by default; verify once and keep consistent.
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple

import math
import random

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

try:
    from qiskit_aer import AerSimulator  # type: ignore
except Exception:  # pragma: no cover
    AerSimulator = None  # type: ignore

try:
    from scipy.stats import chi2  # type: ignore
except Exception:  # pragma: no cover
    chi2 = None  # type: ignore


# -----------------------------
# Runner protocol (plug-in point)
# -----------------------------
class CountsRunner(Protocol):
    """A minimal interface to execute ONE circuit and return counts dict."""

    def run_counts(self, circuit: QuantumCircuit, shots: int) -> Dict[str, int]: ...


class AerCountsRunner:
    """
    Default counts runner using qiskit-aer AerSimulator.
    You can replace this with your AerBatchRunner wrapper.
    """

    def __init__(self, seed_simulator: Optional[int] = None):
        if AerSimulator is None:
            raise RuntimeError(
                "qiskit-aer is not available; provide a custom CountsRunner."
            )
        self.backend = AerSimulator()
        self.seed_simulator = seed_simulator

    def run_counts(self, circuit: QuantumCircuit, shots: int) -> Dict[str, int]:
        if shots <= 0:
            return {}
        # Important: shots applies to the single experiment
        job = self.backend.run(
            circuit,
            shots=int(shots),
            seed_simulator=(
                int(self.seed_simulator) if self.seed_simulator is not None else None
            ),
        )
        res = job.result()
        counts = res.get_counts(0)  # single circuit
        # Qiskit may return counts keys with spaces for multiple cregs; our measure uses one creg.
        return {str(k).replace(" ", ""): int(v) for k, v in dict(counts).items()}


# -----------------------------
# Config / record types
# -----------------------------
@dataclass(frozen=True)
class QuSBTGAConfig:
    # suite size selection
    beta: float = 0.05
    M: Optional[int] = None  # if provided, overrides beta

    # GA
    population_size: int = 10
    offspring_size: int = 10
    max_evaluations: int = 500

    # Budget (shots) for mutant only
    budget_shots: int = 200_000

    # Oracle
    alpha: float = 0.01  # significance level
    q_head: float = (
        0.20  # probability mass kept as head singletons (subject to expected>=min_exp)
    )
    min_exp: float = (
        5.0  # minimum expected count per (tail) bucket, and to keep head singleton
    )

    # Seed->support/shots
    eps_num: float = 1e-15  # numerical zero for prob_out
    t_count: float = 1.0  # expected-count threshold to keep an outcome in support
    max_iter: int = 3  # self-consistency iterations for support/shots

    # RNG
    rng_seed: Optional[int] = None

    # Optional: if True, allow duplicates in a suite (matches QuSBT/jMetal bounds default)
    allow_duplicates: bool = True


@dataclass
class PSRecord:
    # exact seed distribution on output register (restricted to support domain we considered)
    prob_out: Dict[str, float]
    support: Set[str]
    n_shots: int
    bucket_of: Dict[str, int]
    p_bucket: List[float]


@dataclass
class GAIndividual:
    suite: List[int]  # List[int] length M
    fitness: Optional[int] = None  # #fails
    cost: Optional[int] = None  # shots cost (sum per-input)


# -----------------------------
# Utility: bits / circuits
# -----------------------------
def int_to_bits(x: int, n: int) -> str:
    return format(int(x), f"0{int(n)}b")


def prepare_input_circuit(
    num_qubits: int, input_ids: Sequence[int], input_int: int
) -> QuantumCircuit:
    """
    Prepare computational-basis input by applying X on input_ids where bit=1.
    Convention: int_to_bits uses MSB..LSB; we map so that input_ids[j] corresponds to bitstring position j.
    This matches the common convention in many codebases, but verify once in your pipeline.
    """
    n = len(input_ids)
    b = int_to_bits(input_int, n)
    qc = QuantumCircuit(num_qubits)
    for j, qid in enumerate(input_ids):
        if b[j] == "1":
            qc.x(int(qid))
    return qc


def measure_output_circuit(
    num_qubits: int, output_ids: Sequence[int]
) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits, len(output_ids))
    for ci, qid in enumerate(output_ids):
        qc.measure(int(qid), ci)
    return qc


# -----------------------------
# Seed probability on outputID
# -----------------------------
def seed_prob_out_statevector(
    base_circuit: QuantumCircuit,
    num_qubits: int,
    input_ids: Sequence[int],
    output_ids: Sequence[int],
    input_int: int,
) -> Dict[str, float]:
    """
    Build qc_in + base_circuit, compute statevector, and marginalize to output_ids.

    IMPORTANT: Statevector.probabilities_dict(qargs=...) uses Qiskit's bit-ordering.
    Since we measure output_ids into classical bits in increasing ci order, ensure
    the bitstring keys here match the counts keys from measurement.
    """
    qc_in = prepare_input_circuit(num_qubits, input_ids, input_int)
    qc = qc_in.compose(base_circuit)

    sv = Statevector.from_instruction(qc)
    # probabilities_dict with qargs returns bitstrings of those qubits only
    # keys are strings like '0101'
    prob = sv.probabilities_dict(qargs=list(output_ids))
    # Ensure normal dict[ str -> float ]
    return {str(k): float(v) for k, v in dict(prob).items()}


# -----------------------------
# Support + shots self-consistency
# -----------------------------
def derive_support_and_shots(
    prob_out: Dict[str, float],
    eps_num: float,
    t_count: float,
    max_iter: int,
) -> Tuple[Set[str], int]:
    # initial support: numerically non-zero
    S: Set[str] = {h for h, p in prob_out.items() if p > eps_num}
    # guard: avoid empty
    if not S:
        # if truly zero everywhere (shouldn't happen), keep the max-prob state
        h_max = max(prob_out.items(), key=lambda kv: kv[1])[0] if prob_out else "0"
        S = {h_max}

    # fixed-point pruning
    for _ in range(max(1, int(max_iter))):
        n = 100 * len(S)
        if n <= 0:
            n = 100
        S_new = {h for h in S if (n * prob_out.get(h, 0.0)) >= t_count}
        if not S_new:
            # never drop to empty; keep the max-prob within current S
            h_max = max(S, key=lambda h: prob_out.get(h, 0.0))
            S_new = {h_max}
        if S_new == S:
            break
        S = S_new

    n = 100 * len(S)
    if n <= 0:
        n = 100
    return S, int(n)


# -----------------------------
# Hybrid buckets: probability mass head + tail T1
# -----------------------------
def build_hybrid_buckets(
    prob_out: Dict[str, float],
    support: Set[str],
    n_shots: int,
    q_head: float,
    min_exp: float,
) -> Tuple[Dict[str, int], List[float]]:
    hs = sorted(list(support), key=lambda h: prob_out.get(h, 0.0), reverse=True)

    # Choose HEAD by cumulative probability mass
    head: List[str] = []
    cum = 0.0
    for h in hs:
        ph = float(prob_out.get(h, 0.0))
        if ph <= 0.0:
            continue
        head.append(h)
        cum += ph
        if cum >= float(q_head):
            break

    # Keep head singletons only if expected count enough
    head_keep = [h for h in head if (n_shots * prob_out.get(h, 0.0)) >= float(min_exp)]
    head_set = set(head_keep)

    tail = [h for h in hs if h not in head_set]

    bucket_of: Dict[str, int] = {}
    p_bucket: List[float] = []

    # Singletons for head
    for h in head_keep:
        b = len(p_bucket)
        bucket_of[h] = b
        p_bucket.append(float(prob_out.get(h, 0.0)))

    # Tail T1 greedy packing by expected count
    if tail:
        cur_b = len(p_bucket)
        p_bucket.append(0.0)
        cur_exp = 0.0
        for h in tail:
            bucket_of[h] = cur_b
            ph = float(prob_out.get(h, 0.0))
            p_bucket[cur_b] += ph
            cur_exp += float(n_shots) * ph
            if cur_exp >= float(min_exp):
                cur_exp = 0.0
                cur_b += 1
                p_bucket.append(0.0)

        # Remove last empty bucket if created
        if p_bucket and abs(p_bucket[-1]) < 1e-18:
            p_bucket.pop()

    # Normalize p_bucket numerically (should already sum close to <=1; support may exclude eps states)
    s = sum(p_bucket)
    if s > 0:
        # keep as-is; DO NOT renormalize aggressively (QuSBT assumes PS sums to 1 on full outputs),
        # but for support-pruned + eps filtering you may choose to renormalize.
        # For conservative (lower FPR), we keep raw mass; expected counts use n_shots*mass.
        pass

    return bucket_of, p_bucket


# -----------------------------
# Chi-square p-value (Python)
# -----------------------------
def chi_square_pvalue(observed: List[int], expected: List[float]) -> float:
    """
    Pearson chi-square GOF test p-value.
    - df = k - 1 (no parameters estimated)
    - returns 1.0 if test is degenerate (k<=1 or sum(expected)==0)
    """
    k = min(len(observed), len(expected))
    if k <= 1:
        return 1.0
    # Filter categories with expected <= 0 to avoid division by zero
    obs_f: List[float] = []
    exp_f: List[float] = []
    for i in range(k):
        e = float(expected[i])
        if e <= 0.0:
            continue
        obs_f.append(float(observed[i]))
        exp_f.append(e)
    if len(exp_f) <= 1:
        return 1.0

    stat = 0.0
    for o, e in zip(obs_f, exp_f):
        diff = o - e
        stat += (diff * diff) / e

    df = max(1, len(exp_f) - 1)
    if chi2 is None:
        # Fallback: very rough (no scipy). Return conservative non-reject.
        return 1.0
    # survival function = 1 - cdf
    return float(chi2.sf(stat, df))


# -----------------------------
# QuSBT GA runner (strict S1 blocks)
# -----------------------------
class QuSBTBlackboxGARunner:
    def __init__(
        self,
        *,
        original_circuit: QuantumCircuit,
        mutant_circuit: QuantumCircuit,
        input_ids: Sequence[int],
        output_ids: Sequence[int],
        cfg: QuSBTGAConfig,
        counts_runner: Optional[CountsRunner] = None,
        # Optional logger: called with JSON-serializable dicts
        logger: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.original_circuit = original_circuit
        self.mutant_circuit = mutant_circuit
        self.input_ids = list(map(int, input_ids))
        self.output_ids = list(map(int, output_ids))
        self.cfg = cfg
        self.logger = logger

        self.num_qubits = int(original_circuit.num_qubits)
        if self.num_qubits != int(mutant_circuit.num_qubits):
            raise ValueError(
                "original_circuit and mutant_circuit must have same num_qubits"
            )

        self.n_inputs = len(self.input_ids)
        self.DI_size = 2**self.n_inputs

        # counts runner
        self.counts_runner: CountsRunner = counts_runner or AerCountsRunner(
            seed_simulator=cfg.rng_seed
        )

        # measurement circuit (force measure outputID)
        self.qc_meas = measure_output_circuit(self.num_qubits, self.output_ids)

        # RNG
        self.rng = random.Random(cfg.rng_seed)

        # seed PS cache (lazy)
        self._ps_cache: Dict[int, PSRecord] = {}

    # ---------- logging ----------
    def _log(self, obj: Dict[str, Any]) -> None:
        if self.logger is not None:
            self.logger(obj)

    # ---------- suite size ----------
    def suite_size_M(self) -> int:
        if self.cfg.M is not None:
            M = int(self.cfg.M)
        else:
            M = int(math.ceil(self.DI_size * float(self.cfg.beta)))
        # safety
        if M <= 0:
            M = 1
        # if you want "if DI smaller than M then use all", clamp here:
        if M > self.DI_size:
            M = self.DI_size
        return M

    # ---------- PS record ----------
    def _get_ps(self, input_int: int) -> PSRecord:
        input_int = int(input_int)
        if input_int in self._ps_cache:
            return self._ps_cache[input_int]

        prob_out = seed_prob_out_statevector(
            self.original_circuit,
            self.num_qubits,
            self.input_ids,
            self.output_ids,
            input_int,
        )
        support, n_shots = derive_support_and_shots(
            prob_out,
            eps_num=float(self.cfg.eps_num),
            t_count=float(self.cfg.t_count),
            max_iter=int(self.cfg.max_iter),
        )
        bucket_of, p_bucket = build_hybrid_buckets(
            prob_out,
            support,
            n_shots=int(n_shots),
            q_head=float(self.cfg.q_head),
            min_exp=float(self.cfg.min_exp),
        )

        rec = PSRecord(
            prob_out=prob_out,
            support=support,
            n_shots=int(n_shots),
            bucket_of=bucket_of,
            p_bucket=p_bucket,
        )
        self._ps_cache[input_int] = rec
        return rec

    # ---------- execution ----------
    def _run_mutant_counts(self, input_int: int, shots: int) -> Dict[str, int]:
        qc_in = prepare_input_circuit(self.num_qubits, self.input_ids, int(input_int))
        qc_exec = qc_in.compose(self.mutant_circuit).compose(self.qc_meas)
        return self.counts_runner.run_counts(qc_exec, int(shots))

    # ---------- oracle per input ----------
    def _oracle_input(self, input_int: int, counts: Dict[str, int]) -> str:
        rec = self._get_ps(input_int)

        # UOF
        for h, c in counts.items():
            if int(c) > 0 and h not in rec.support:
                return "uof"

        # WODF (bucketed chi-square)
        B = len(rec.p_bucket)
        if B <= 1:
            return "pass"

        O = [0] * B
        for h, c in counts.items():
            if h in rec.support:
                b = rec.bucket_of.get(h, None)
                if b is not None and 0 <= b < B:
                    O[b] += int(c)

        E = [float(rec.n_shots) * float(pb) for pb in rec.p_bucket]
        pval = chi_square_pvalue(O, E)
        if pval < float(self.cfg.alpha):
            return "wodf"
        return "pass"

    # ---------- fitness / cost ----------
    def _suite_cost(self, suite: Sequence[int]) -> int:
        total = 0
        for x in suite:
            total += int(self._get_ps(int(x)).n_shots)
        return int(total)

    def _suite_fitness(self, suite: Sequence[int]) -> Tuple[int, Dict[str, int]]:
        """
        Returns (fails, breakdown dict).
        breakdown keys: pass/uof/wodf
        """
        fails = 0
        breakdown = {"pass": 0, "uof": 0, "wodf": 0}
        for x in suite:
            rec = self._get_ps(int(x))
            counts = self._run_mutant_counts(int(x), rec.n_shots)
            verdict = self._oracle_input(int(x), counts)
            breakdown[verdict] = breakdown.get(verdict, 0) + 1
            if verdict != "pass":
                fails += 1
        return int(fails), breakdown

    # ---------- GA operators (simple, close to QuSBT spirit) ----------
    def _init_population(self, P: int, M: int) -> List[GAIndividual]:
        pop: List[GAIndividual] = []
        for _ in range(int(P)):
            suite: List[int] = []
            for _ in range(int(M)):
                suite.append(self.rng.randrange(0, self.DI_size))
            pop.append(GAIndividual(suite=suite))
        return pop

    def _select_parent(self, pop: List[GAIndividual]) -> GAIndividual:
        # Binary tournament selection (common in GA; stable and simple)
        a = self.rng.choice(pop)
        b = self.rng.choice(pop)
        fa = a.fitness if a.fitness is not None else -(10**9)
        fb = b.fitness if b.fitness is not None else -(10**9)
        return a if fa >= fb else b

    def _crossover(
        self, p1: Sequence[int], p2: Sequence[int], prob: float = 0.9
    ) -> Tuple[List[int], List[int]]:
        if self.rng.random() >= float(prob) or len(p1) <= 1:
            return list(p1), list(p2)
        # 1-point crossover
        cut = self.rng.randrange(1, len(p1))
        c1 = list(p1[:cut]) + list(p2[cut:])
        c2 = list(p2[:cut]) + list(p1[cut:])
        return c1, c2

    def _mutate(self, suite: List[int], prob: float) -> List[int]:
        # Integer mutation: with probability per gene, resample uniformly
        out = list(suite)
        for i in range(len(out)):
            if self.rng.random() < float(prob):
                out[i] = self.rng.randrange(0, self.DI_size)
        return out

    # ---------- Main run ----------
    def run(self) -> Dict[str, Any]:
        M = self.suite_size_M()
        P = int(self.cfg.population_size)
        O = int(self.cfg.offspring_size)
        max_evals = int(self.cfg.max_evaluations)
        budget = int(self.cfg.budget_shots)

        # mutation probability default ~ 1/M (as QuSBT / jMetal default)
        mut_prob = 1.0 / float(M)

        # initialize
        population = self._init_population(P, M)
        evaluations = 0

        best_suite: Optional[List[int]] = None
        best_fitness: int = -1
        best_breakdown: Optional[Dict[str, int]] = None

        # Helper: plan a strict S1 block (evaluate a list of individuals fully)
        def eval_block(block: List[GAIndividual]) -> Tuple[bool, int]:
            nonlocal budget, evaluations, best_suite, best_fitness, best_breakdown
            need = 0
            for ind in block:
                if ind.cost is None:
                    ind.cost = self._suite_cost(ind.suite)
                need += int(ind.cost)
            if budget < need:
                return False, need  # cannot start this block

            # evaluate all
            for ind in block:
                f, breakdown = self._suite_fitness(ind.suite)
                ind.fitness = int(f)
                # cost is deterministic; deduct after evaluation
                budget -= int(ind.cost or 0)
                evaluations += 1

                if ind.fitness > best_fitness:
                    best_fitness = int(ind.fitness)
                    best_suite = list(ind.suite)
                    best_breakdown = dict(breakdown)

                self._log(
                    {
                        "event": "eval",
                        "evaluations": evaluations,
                        "budget_left": budget,
                        "fitness": ind.fitness,
                        "suite_cost": int(ind.cost or 0),
                        "breakdown": breakdown,
                    }
                )
            return True, need

        # Block 0: evaluate initial population fully (strict S1)
        ok, need0 = eval_block(population)
        if not ok:
            return {
                "status": "budget_too_small_for_initial_population",
                "budget_total": int(self.cfg.budget_shots),
                "budget_left": budget,
                "need_for_initial_block": int(need0),
                "evaluations_done": evaluations,
                "best_fitness": best_fitness,
                "best_suite": best_suite,
            }

        # Subsequent blocks: evaluate OFFSPRING blocks (size O) strictly S1
        # This is close to standard GA evaluation flow: you evaluate newly generated solutions.
        while evaluations < max_evals and budget > 0:
            # produce offspring block
            offspring: List[GAIndividual] = []
            while len(offspring) < O:
                p1 = self._select_parent(population)
                p2 = self._select_parent(population)
                c1, c2 = self._crossover(p1.suite, p2.suite, prob=float(0.9))
                c1 = self._mutate(c1, prob=mut_prob)
                c2 = self._mutate(c2, prob=mut_prob)
                offspring.append(GAIndividual(suite=c1))
                if len(offspring) < O:
                    offspring.append(GAIndividual(suite=c2))

            # Strict S1: if cannot evaluate entire offspring block, stop at previous completed block
            ok, need = eval_block(offspring)
            if not ok:
                break

            # Replacement: (mu + lambda) keep best P among population + offspring (simple, stable)
            combined = population + offspring
            combined.sort(
                key=lambda ind: (ind.fitness if ind.fitness is not None else -(10**9)),
                reverse=True,
            )
            population = combined[:P]

        return {
            "status": "ok",
            "suite_size_M": M,
            "population_size": P,
            "offspring_size": O,
            "max_evaluations": max_evals,
            "evaluations_done": evaluations,
            "budget_total": int(self.cfg.budget_shots),
            "budget_left": int(budget),
            "best_fitness": int(best_fitness),
            "best_suite": best_suite,
            "best_suite_bitstrings": (
                [int_to_bits(x, self.n_inputs) for x in best_suite]
                if best_suite is not None
                else None
            ),
            "best_breakdown": best_breakdown,
            "ps_cache_size": len(self._ps_cache),
            "oracle_cfg": {
                "alpha": float(self.cfg.alpha),
                "q_head": float(self.cfg.q_head),
                "min_exp": float(self.cfg.min_exp),
                "eps_num": float(self.cfg.eps_num),
                "t_count": float(self.cfg.t_count),
                "max_iter": int(self.cfg.max_iter),
            },
        }


# -----------------------------
# Example usage (delete/adjust in your repo)
# -----------------------------
if __name__ == "__main__":
    # Minimal smoke example (requires you to fill circuits)
    # qc_seed = QuantumCircuit(2) ...
    # qc_mut = QuantumCircuit(2) ...
    # runner = QuSBTBlackboxGARunner(
    #     original_circuit=qc_seed,
    #     mutant_circuit=qc_mut,
    #     input_ids=[0,1],
    #     output_ids=[0,1],
    #     cfg=QuSBTGAConfig(budget_shots=50_000, rng_seed=0),
    # )
    # out = runner.run()
    # print(out)
    pass
