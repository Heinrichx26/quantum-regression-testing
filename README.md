# Context-Sensitive Regression Testing for Quantum Software Under Coherent Control

A library upgrade can preserve standalone measurement probabilities and change the output of a caller that applies the same operation under coherent control. This repository contains the tests, exported operators, trial records, and analysis for the study of 19 repairs in Qiskit, PennyLane, and Cirq.

## Check the main results

Run this command from the repository root with Python 3.11. It uses the standard library and works offline.

```sh
python src/regression/check_results.py
```

The script counts mode changes from individual inputs, reconstructs exact recovery from trial hits and false alarms, and sums execution costs. For the primary comparison, 14 repairs, five simulated device calibrations, and 256 repetitions give 17,920 suites per policy.

| Outcome | Direct, fixed allocation | Reflected, adaptive allocation |
| --- | ---: | ---: |
| Complete affected set recovered | 20.05% | 98.14% |
| Mean circuit executions per suite | 1,156.57 | 208.70 |

Across the 303 inputs with a unique most likely output at each precision, 158 three-bit codes and 233 five-bit codes change. When displacement must reach one eighth of a turn, the counts are 158 and 125.

## Recalculate the analyses and figures

Use a Python 3.11 virtual environment. Install the packages and download two public measurement records. The download script checks each record against the SHA-256 digest in [the measurement protocol](data/regression/release_catalog/grid_protocol.json).

```sh
python -m pip install -r requirements.txt
python src/regression/fetch_counts.py
python src/regression/release_audit.py smoke
```

After the smoke check, the following commands check the archived inputs and regenerate the analysis tables. The first command reads several million trials. Keep Python assertions enabled. The plotting command can run independently on the checked-in tables and writes seven figures in PDF and SVG format.

```sh
python src/regression/release_audit.py full
python src/regression/blind_audit.py full
python src/regression/impact_trends.py full
python src/regression/phase_distance.py full
python src/regression/caller_report.py full
python src/regression/plot_manuscript.py
```

## Find the inputs and methods

- [Exported operators](data/regression/angles) and [compiled experiments](data/regression/release_catalog) record the version pairs, inputs, test settings, and protocol checksums.
- [Repair sources](results/regression/release_catalog/repair_sources_full.csv) identify the original reports. The [caller table](results/regression/release_catalog/caller_report_full.csv) gives each input, precision, pair of outputs, and circular displacement.
- [Trial records and analysis tables](results/regression/release_catalog) include the compressed per-trial records, [recovery estimates](results/regression/release_catalog/verified_summary_full.csv), [paired comparisons](results/regression/release_catalog/paired_effects_full.csv), and [histogram reuse counts](results/regression/release_catalog/reuse_full.csv). The panel named `fresh_full` uses new parameters and is analyzed separately from the historical inputs.

The experiment drivers in [src/regression](src/regression) accept `smoke` or `full`. Run a smoke check first, for example `python src/regression/placement_study.py smoke`. Use a separate checkout for new simulations because the drivers write to the same data and results directories as the archived observations.

| Study component | Drivers |
| --- | --- |
| Suite compilation, fixed and adaptive allocation, physical placement | `release_catalog.py`, `release_budget.py`, `placement_study.py` |
| Blinded comparison and additional repairs | `blinded_releases.py`, `additional_releases.py` |
| Phase estimation and public library calls | `downstream_qpe.py`, `impact_replay.py`, `public_chain.py` |
| Histogram reuse and noise | `client_reuse.py`, `native_normalized.py`, `evolution_study.py` |
| Replay of measured counts from Fez and Marrakesh | `grid_replay.py` |

The analyses above use the exported records. Regenerating historical library calls requires the corresponding versions in isolated directories under `src/regression/vendor/`. The Qiskit loader uses `v0_23_3`, `v0_24_2`, and `v0_45_0` for Qiskit Terra, then `v1_3_1`, `v2_5_0`, and `v2_6_2` for Qiskit. The base environment supplies Qiskit 2.4.2. The PennyLane loader maps `pl041` and `pl042` to 0.41.1 and 0.42.0. The Cirq loader uses `cirq14` and `cirq15` for cirq-core 1.4.1 and 1.5.0, with 1.6.1 in its calling environment.

## Sources and licenses

The original study code is available under the [MIT License](LICENSE).

- The [QDoctor source](https://github.com/logQAQ/q_doctor/tree/8fdfd27cd43f42d32c0c22d9b9602701934d34e4) used by the comparison retains its [MIT License](src/regression/vendor/q_doctor/LICENSE).
- The 2,292 [Qiskit release notes](https://github.com/Qiskit/qiskit/tree/fe4afe3c8268a9da0a23119dfe935cc1fc3c0981/releasenotes/notes) in `data/regression/qiskit_notes.zip` are distributed under the [Apache License 2.0](data/regression/QISKIT-LICENSE.txt).
- The original Fez and Marrakesh measurements are retrieved from the [Bell measurement archive](https://github.com/3axap4eHko/bell-curve-asymmetry/tree/d66648bdac4de419d17d08c8f6804286b8cd852d/data).
