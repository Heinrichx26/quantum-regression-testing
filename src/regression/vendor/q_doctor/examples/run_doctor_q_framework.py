from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

from qiskit import QuantumCircuit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qmutest.core.inputs import ConcentratedEntangledInputMutator
from qmutest.core.io.folder_mutants import FolderMutantGenerator
from qmutest.core.io.py_module_loader import PyModuleCircuitLoader
from qmutest.core.oracle.metrics import jsd_from_prob_dicts
from qmutest.core.testing.oracle_based_chunk import OracleBasedChunkMutationTester
from qmutest.core.testing.trace_tester import TraceChunkMutationTester
from qmutest.runner.step_experiment_runner import StepExperimentRunner


THRESHOLD_JSD = 1e-3
DEFAULT_DATASET_ROOT = REPO_ROOT / "examples" / "benchmarks" / "doctor_q_tiny"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "examples" / "generated" / "doctor_q_tiny"
CPU_AER_RUN_OPTION = {
    "method": "statevector",
    "device": "CPU",
    "max_parallel_experiments": 8,
    "max_parallel_shots": 1,
}


def payload_to_jsonable(payload: Any) -> Any:
    if is_dataclass(payload):
        return asdict(payload)
    if hasattr(payload, "__dict__"):
        return dict(vars(payload))
    return payload


def jsd_oracle_factory(payload: Any, *, threshold: float = THRESHOLD_JSD):
    def oracle(
        original_probs: Dict[str, float],
        mutant_probs: Dict[str, float],
    ) -> Dict[str, Any]:
        score = max(0.0, jsd_from_prob_dicts(original_probs, mutant_probs))
        return {
            "killed": bool(score > threshold),
            "score": float(score),
            "metric": "jsd",
            "details": {
                "threshold": float(threshold),
                "payload": payload_to_jsonable(payload),
            },
        }

    return oracle


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def create_demo_dataset(root: Path) -> None:
    """Create a tiny folder-format dataset with one seed and one mutant."""
    if root.exists():
        shutil.rmtree(root)

    write_text(
        root / "Origin_Programs" / "bell_analyzer.py",
        """from qiskit import QuantumCircuit

qc = QuantumCircuit(2, name="bell_analyzer")
qc.h(0)
qc.cx(0, 1)
qc.h(1)
""",
    )

    mutant_root = root / "Mutated_Programs" / "Mutants_bell_analyzer"
    write_text(
        mutant_root / "phase_fault.py",
        """import math
from qiskit import QuantumCircuit

qc = QuantumCircuit(2, name="bell_analyzer_phase_fault")
qc.h(0)
qc.cx(0, 1)
qc.p(math.pi / 4, 1)
qc.h(1)
""",
    )

def build_mutator(
    *,
    seed: int,
    return_counts: bool,
    observe_mode: str,
) -> ConcentratedEntangledInputMutator:
    return ConcentratedEntangledInputMutator(
        seed=seed,
        theta_zero_frac=0.0,
        enable_phase=True,
        entangle_mode="mode1",
        controlled_gate="mix",
        entangle_depth=2,
        prefer_active_anchor=True,
        oracle_factories=[jsd_oracle_factory],
        observe_type="prob_dict",
        observe_mode=observe_mode,
        return_counts=return_counts,
    )


def load_demo_circuits(dataset_root: Path) -> tuple[QuantumCircuit, Dict[str, QuantumCircuit]]:
    loader = PyModuleCircuitLoader(verbose=False)
    original = loader.load(dataset_root / "Origin_Programs" / "bell_analyzer.py")
    mutants = FolderMutantGenerator(
        folder_path=dataset_root / "Mutated_Programs" / "Mutants_bell_analyzer",
        original_circuit=original,
        loader=loader,
    ).load_all()
    return original, mutants


def run_integrated_oracle(
    dataset_root: Path,
    output_root: Path,
    *,
    num_cases: int,
    seed: int,
) -> Dict[str, Any]:
    original, mutants = load_demo_circuits(dataset_root)
    tester = OracleBasedChunkMutationTester(
        original_circuit=original,
        original_circuit_name="bell_analyzer",
        mutants=mutants,
        input_mutator=build_mutator(
            seed=seed,
            return_counts=False,
            observe_mode="statevector",
        ),
        num_tests=num_cases,
        seed=seed,
        chunk_size=32,
        batch_size=32,
        job_timeout_seconds=7200,
        aer_run_option=CPU_AER_RUN_OPTION,
        record_file=str(output_root / "oracle_records"),
    )
    tester.log_file = str(output_root / "oracle_runner.jsonl")
    return tester.run()


def run_trace_first(
    dataset_root: Path,
    output_root: Path,
    *,
    num_cases: int,
    seed: int,
) -> Dict[str, Any]:
    config = {
        "base_dir": str(dataset_root),
        "log_dir": str(output_root / "trace_logs"),
        "record_root": str(output_root / "trace_records"),
        "program_names": ["bell_analyzer"],
        "inputs_generator": ConcentratedEntangledInputMutator,
        "input_generator_config": {
            "theta_zero_frac": 0.0,
            "enable_phase": True,
            "entangle_mode": "mode1",
            "controlled_gate": "mix",
            "entangle_depth": 2,
            "prefer_active_anchor": True,
            "oracle_factories": [jsd_oracle_factory],
            "observe_type": "prob_dict",
            "observe_mode": "shots",
            "return_counts": True,
            "shots": 4096,
        },
        "tester_class": TraceChunkMutationTester,
        "tester_config": {
            "chunk_size": 32,
            "batch_size": 32,
            "job_timeout_seconds": 7200,
            "aer_run_option": CPU_AER_RUN_OPTION,
        },
        "num_tests_per_mutant": int(num_cases),
        "seed": int(seed),
        "seed_pool_size": 1,
        "summary_write_json": False,
        "verbose": False,
    }
    runner = StepExperimentRunner(config)
    return runner.run_all_experiments()


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def counts_to_probs(counts: Dict[str, int]) -> Dict[str, float]:
    total = float(sum(int(v) for v in counts.values()))
    if total <= 0:
        return {}
    return {str(k): float(v) / total for k, v in counts.items()}


def evaluate_trace_records(
    record_root: Path,
    *,
    origin_stem: str = "bell_analyzer",
    threshold: float = THRESHOLD_JSD,
) -> Dict[str, Any]:
    seed_dir = record_root / origin_stem
    results_path = seed_dir / "results.jsonl"

    seed_by_case: Dict[str, Dict[str, float]] = {}
    mutants_by_name: Dict[str, list[tuple[str, Dict[str, float]]]] = {}

    for rec in iter_jsonl(results_path):
        case_id = str(rec["case_id"])
        probs = counts_to_probs(rec["counts"])
        program = rec.get("program", {})
        if program.get("kind") == "seed":
            seed_by_case[case_id] = probs
        elif program.get("kind") == "mutant":
            name = str(program["name"])
            mutants_by_name.setdefault(name, []).append((case_id, probs))

    per_mutant: Dict[str, Any] = {}
    for name, observations in sorted(mutants_by_name.items()):
        killed = False
        first_score = 0.0
        first_case_id = None
        for case_id, mutant_probs in observations:
            original_probs = seed_by_case[case_id]
            score = max(0.0, jsd_from_prob_dicts(original_probs, mutant_probs))
            if score > threshold:
                killed = True
                first_score = float(score)
                first_case_id = case_id
                break
        per_mutant[name] = {
            "killed": killed,
            "first_kill_case_id": first_case_id,
            "first_kill_score": first_score,
        }

    total = len(per_mutant)
    killed_count = sum(1 for item in per_mutant.values() if item["killed"])
    return {
        "total_mutants": total,
        "killed_mutants": killed_count,
        "kill_rate": float(killed_count) / float(total) if total else 0.0,
        "threshold": float(threshold),
        "per_mutant": per_mutant,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal Doctor-Q framework example."
    )
    parser.add_argument(
        "--mode",
        choices=["oracle", "trace", "both"],
        default="both",
        help="Run integrated oracle execution, trace-first execution, or both.",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help=(
            "Optional scratch directory. If set, the script creates a fresh "
            "demo dataset under <workdir>/dataset and writes outputs under "
            "<workdir>/outputs."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Folder-format benchmark root to run when --workdir is not set.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory used when --workdir is not set.",
    )
    parser.add_argument(
        "--num-cases",
        type=int,
        default=1,
        help="Number of generated Doctor-Q input cases.",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workdir is not None:
        dataset_root = args.workdir / "dataset"
        output_root = args.workdir / "outputs"
        create_demo_dataset(dataset_root)
    else:
        dataset_root = args.dataset_root
        output_root = args.output_root
        if not dataset_root.exists():
            create_demo_dataset(dataset_root)

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"dataset_root={dataset_root}")
    print(f"output_root={output_root}")

    if args.mode in {"oracle", "both"}:
        summary = run_integrated_oracle(
            dataset_root,
            output_root,
            num_cases=args.num_cases,
            seed=args.seed,
        )
        print("\n[integrated oracle execution]")
        print(json.dumps(summary, indent=2, default=str))

    if args.mode in {"trace", "both"}:
        trace_summary = run_trace_first(
            dataset_root,
            output_root,
            num_cases=args.num_cases,
            seed=args.seed,
        )
        offline_summary = evaluate_trace_records(output_root / "trace_records")
        print("\n[trace-first execution]")
        print(json.dumps(trace_summary, indent=2, default=str))
        print("\n[offline JSD oracle on trace records]")
        print(json.dumps(offline_summary, indent=2, default=str))


if __name__ == "__main__":
    main()
