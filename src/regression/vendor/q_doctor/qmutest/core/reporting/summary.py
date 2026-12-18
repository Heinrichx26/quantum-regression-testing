from __future__ import annotations

import datetime
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def calculate_summary(all_results: Dict[str, Any]) -> Dict[str, Any]:
    completed = [r for r in all_results.values() if r.get("status") == "completed"]
    failed = [r for r in all_results.values() if r.get("status") in ["failed", "error"]]
    skipped = [r for r in all_results.values() if r.get("status") == "skipped"]

    total_mutants = 0
    total_killed = 0
    total_mutants_with_kill_metrics = 0
    kill_rates = []
    total_mutant_folders = 0

    for exp in completed:
        stats = exp.get("test_stats") or {}
        total_mutants += int(stats.get("total_mutants", 0))
        if "killed_mutants" in stats and "kill_rate" in stats:
            total_killed += int(stats.get("killed_mutants", 0))
            total_mutants_with_kill_metrics += int(stats.get("total_mutants", 0))
            kill_rates.append(float(stats.get("kill_rate", 0.0)))
        if exp.get("mutant_info"):
            total_mutant_folders += 1

    overall_kill_rate = (
        total_killed / total_mutants_with_kill_metrics
        if total_mutants_with_kill_metrics > 0
        else 0.0
    )

    kr_stats = None
    if kill_rates:
        kr_stats = {
            "mean": float(np.mean(kill_rates)),
            "std": float(np.std(kill_rates)) if len(kill_rates) > 1 else 0.0,
            "min": float(min(kill_rates)),
            "max": float(max(kill_rates)),
        }

    return {
        "total_experiments": len(all_results),
        "completed": len(completed),
        "failed": len(failed),
        "skipped": len(skipped),
        "total_mutants": total_mutants,
        "total_killed": total_killed,
        "total_mutants_with_kill_metrics": total_mutants_with_kill_metrics,
        "overall_kill_rate": overall_kill_rate,
        "kill_rate_stats": kr_stats,
        "kill_metrics_available": bool(kill_rates),
        "total_mutant_folders": total_mutant_folders,
    }


def write_reports(
    log_dir: Path,
    config: Dict[str, Any],
    all_results: Dict[str, Any],
    total_time: float,
    *,
    write_json: bool = False,
) -> Tuple[Optional[Path], Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = calculate_summary(all_results)

    ts = int(time.time())
    report_file = log_dir / f"experiment_summary_{ts}.json" if write_json else None
    text_report = log_dir / f"experiment_summary_{ts}.txt"

    report_data = {
        "config": config,
        "summary": summary,
        "experiments": all_results,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_seconds": total_time,
    }

    if report_file is not None:
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, default=str, ensure_ascii=False)

    with open(text_report, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("Quantum Program Mutation Testing Summary Report (qmutest)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Experiment time: {report_data['timestamp']}\n")
        f.write(f"Total elapsed time: {total_time:.2f}s ({total_time / 60:.2f} minutes)\n")
        f.write(f"Base directory: {config.get('base_dir')}\n\n")

        f.write("Configuration:\n")
        for k, v in config.items():
            if k != "program_specific_configs":
                f.write(f"  {k}: {v}\n")

        f.write("\nSummary Statistics:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Total experiments: {summary['total_experiments']}\n")
        f.write(f"  Completed: {summary['completed']}\n")
        f.write(f"  Failed: {summary['failed']}\n")
        f.write(f"  Skipped: {summary['skipped']}\n")
        f.write(f"  Mutant folders: {summary['total_mutant_folders']}\n")
        f.write(f"  Total mutants: {summary['total_mutants']}\n")
        if summary["kill_metrics_available"]:
            f.write(f"  Total killed: {summary['total_killed']}\n")
            f.write(f"  Overall Kill Rate: {summary['overall_kill_rate']:.2%}\n")
        else:
            f.write("  Kill metrics: N/A for this runner output\n")

        if summary.get("kill_rate_stats"):
            stats = summary["kill_rate_stats"]
            f.write("\n  Kill Rate Statistics:\n")
            f.write(f"    Mean: {stats['mean']:.2%}\n")
            f.write(f"    Std: {stats['std']:.4f}\n")
            f.write(f"    Min: {stats['min']:.2%}\n")
            f.write(f"    Max: {stats['max']:.2%}\n")

        f.write("\nExperiment Details:\n")
        f.write("-" * 80 + "\n")
        for exp_id, exp in all_results.items():
            f.write(f"\nExperiment ID: {exp_id}\n")
            f.write(f"Original file: {exp.get('original_file', 'N/A')}\n")
            f.write(f"Status: {exp.get('status', 'unknown')}\n")

            if exp.get("status") == "completed":
                s = exp.get("test_stats", {})
                f.write(f"  Mutants: {s.get('total_mutants')}\n")
                if "killed_mutants" in s and "kill_rate" in s:
                    f.write(f"  Killed: {s.get('killed_mutants')}\n")
                    f.write(f"  Kill Rate: {float(s.get('kill_rate', 0.0)):.2%}\n")
                else:
                    f.write("  Kill metrics: N/A\n")
                f.write(f"  Tests per mutant: {s.get('tests_per_mutant')}\n")
                f.write(f"  Elapsed time: {float(s.get('elapsed_time', 0.0)):.2f}s\n")
                f.write(f"  Log file: {s.get('log_file', 'N/A')}\n")

            elif exp.get("status") in ["failed", "error"]:
                f.write(f"  Error: {exp.get('error', 'unknown error')}\n")
            elif exp.get("status") == "skipped":
                f.write(f"  Reason: {exp.get('reason', 'unknown reason')}\n")

            f.write("-" * 60 + "\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("Experiment completed\n")
        f.write("=" * 80 + "\n")

    return report_file, text_report
