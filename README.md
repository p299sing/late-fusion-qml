# Late fusion of uncoupled quantum subcircuits

Code, result files and figure scripts for

> **How Much Reconstruction Does Quantum Machine Learning Need? Late Fusion of Uncoupled Quantum Subcircuits.**
> Prabhjot Singh, Adel N. Toosi, Rajkumar Buyya. Submitted to *Quantum Machine Intelligence*, 2026.

Circuit cutting lets a quantum neural network run as small subcircuits, but reassembling its outputs by quasiprobability reconstruction costs a number of subexperiments exponential in the number of cuts. This repository implements and evaluates **late fusion** (subcircuits trained with no cross-cut coupling, combined by a small classical head), the **reconstruction dial** between fusion and full reconstruction (in the physical quasiprobability basis via `qiskit-addon-cutting`), and the **cut-entanglement diagnostic**, against exact reconstruction, prior readouts, and tuned classical baselines.

## Layout

| path | contents |
|---|---|
| `lfqml/` | library: exact statevector simulator (`qsim.py`), two-register QNN and operator-Schmidt cut (`circuits.py`, `cutting.py`), physical QPD dial (`qdial_physical.py`), deep-coupling circuits (`deep_circuits.py`), trainers and heads (`train.py`, `fusion.py`, `models.py`), exact-gradient trainers (`fastgrad.py`), datasets, metrics |
| `experiments/` | one script per study, `python -m experiments.<name>`; each writes `results/<name>_results.json` |
| `results/` | the per-seed result files behind every figure and table in the paper |
| `make_figures.py` | regenerates every figure in `figures/` from `results/` |
| `summarize_results.py` | prints the headline numbers used in the text |
| `tests/` | unit tests (`python -m tests.<name>`): cut reconstruction reproduces the uncut circuit to 1e-10; Qiskit translation and physical dial to 1e-15; exact gradients agree with finite differences and with the reference trainer |
| `docs/ARCHITECTURE.md` | how the pieces fit together and how to extend them |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1          # the experiments parallelise over processes; keep BLAS single-threaded
```

Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, Qiskit 2.5, Qiskit-Aer 0.17, qiskit-addon-cutting 0.10 were used for the paper.

## Reproducing the paper

Table and figure numbers follow the journal build of the December 2026 revision of the manuscript, which is in preparation. The arXiv preprint (v2, October 2026) reports the experiments listed under "Superseded experiments" below; the scripts and result files behind it are unchanged.

| paper element | command |
|---|---|
| Table 3 (standard datasets, every model trained to convergence: coupled reference with linear and MLP head, uncoupled fusion, frozen fusion, Kawase sum; classical anchors on the same splits) | `python -m experiments.exp_benchmarks_uncoupled`, `python -m experiments.exp_benchmarks_classical` |
| Tables 4 and 6 (cross-cut sweep with matched heads, converged training, 2000 test points; both circuit families) | `python -m experiments.exp_controls`, `python -m experiments.exp_controls --ansatz B`, then `python -m experiments.analyze_controls` |
| Fig. 3 (uncoupled vs frozen fusion, fixed budgets) | `python -m experiments.exp_independent`; untrained-circuit control: `exp_random_features` |
| Fig. 2 (cost crossover; library check at fixed shots) | `python -m experiments.exp_scaling`, `exp_qiskit_fixed` |
| Fig. 6 (sampled finite shots; device noise with matched controls) | `python -m experiments.exp_shots_sampled`, `exp_noise_matched` |
| live hardware (needs an IBM account) | `python -m experiments.exp_hardware`, `exp_hardware_budget`; multi-backend sensitivity and the dial on a device: `exp_hardware_qmi budget` / `exp_hardware_qmi dial` → `hardware_qmi_budget.json`, `hardware_qmi_dial.json`; ideal-sampler replay of the equal-budget instances (no account needed): `exp_hardware_shotnoise` |
| physical reconstruction dial (Fig. 8) | `python -m experiments.exp_qdial_physical` |
| diagnostic grid (104 runs, Fig. 9) | `python -m experiments.exp_dense_alpha` |
| what the cut entanglement S_A bounds (appendix A): the withdrawn envelope for the fusion gap, the exact counterexample with the coupling angle fixed at π, and the correlation bound that does hold | `python -m experiments.analyze_sa_envelope` → `sa_envelope_check.json` |
| learned truncation against the dial, including the matched-head control | `python -m experiments.exp_marshall` |
| classical split-feature fusion / train-free proxy | `python -m experiments.exp_classical_split` |
| entangled-data boundary at several shot budgets (Fig. 4) | `python -m experiments.exp_quantum_shots` (single budget: `exp_quantum`) |
| TFIM | `python -m experiments.exp_tfim` |
| Fig. 5(a) (width scaling, exact gradients; every model converged, 12 to 20 qubits) | `python -m experiments.exp_scaleup_exact --widths 12 14 16`, `--sample-sizes`, and for 20 qubits `--widths 20 --seeds S --threads 3` with `LFQML_CHECKPOINTS=<dir>` (one process per seed S = 0..4, 3 to 5 hours each; an interrupted run continues from its saved iterate) |
| gradient variance against width | `python -m experiments.exp_trainability_wide` |
| coupling depth (Figs. 5(b), 7) and widths 4 to 8 | `python -m experiments.exp_multilayer`, `exp_deep_coupling`, `exp_scale_qubits` |
| paired statistics and TOST equivalence (appendix D) | `python -m experiments.analyze_controls` (converged controls → `controls_summary.json`), `python -m experiments.analyze_significance` (fixed-budget studies) |
| second circuit family under fixed budgets | `python -m experiments.exp_independent_ansatzB`, `exp_benchmarks_ansatzB`, then `python -m experiments.analyze_ansatzB` |
| all figures | `python make_figures.py` (two-column sizes, `figures/`); `python make_figures.py --journal` (single-column journal sizes, `figures_qmi/`); `LFQML_PAPER_DIR=/path/to/paper` redirects the output |

### Two trainers

`lfqml/train.py` is the trainer of the published sweeps: L-BFGS-B with finite-difference gradients under a fixed iteration budget. `lfqml/fastgrad.py` trains the same models from the same initial points with exact reverse-mode gradients and runs until the optimiser stops on its own criterion; `tests/test_fastgrad.py` checks its losses and gradients against `train.py`. Two properties of the finite-difference trainer matter when reading older result files:

- a common iteration budget favours the coupled reference, which converges in about 340 iterations on the cross-cut sweep where uncoupled fusion needs about 1260;
- scipy also stops L-BFGS-B after `maxfun` = 15000 loss evaluations, and a finite-difference gradient costs one evaluation per parameter, so a model with N parameters gets at most about 15000/(N+1) iterations whatever `maxiter` says (at most 42 gradient evaluations for 14-qubit fusion, 35 at 16 qubits, 26 at 20). `train.py` now takes `maxfun` explicitly and records `nit`, `nfev` and the stop reason.

### Superseded experiments (kept so that earlier versions of the paper stay reproducible)

| script | what it measured | replaced by |
|---|---|---|
| `exp_benchmarks`, `exp_benchmarks_ansatzB` | standard datasets with **frozen** fusion (a head on the local features of the trained coupled circuit) and a logistic regression on the sum of those features | `exp_benchmarks_uncoupled` |
| `exp_shots`, `exp_shots_total` | frozen fusion with Gaussian noise added to exact features | `exp_shots_sampled` |
| `exp_noise` | device-noise error of a reconstructed value against a fusion probe evaluated without readout error or shot noise | `exp_noise_matched` |
| `exp_qiskit` | the overhead that the library reports (9^k by construction) | `exp_qiskit_fixed` (measured variance) |
| `exp_scaleup`, `exp_scaleup14`, `exp_scaleup14_converged` | scale-up with finite differences; runs at 14 qubits and above were cut short by `maxfun` | `exp_scaleup_exact` |
| `exp_trainability` | gradient variance of a depth-20 probe circuit up to 10 qubits | `exp_trainability_wide` (to 16 qubits, and the paper's own circuits) |
| `results/scaleup_exact_n20_capped150.json` (result file) | three 20-qubit runs whose reference was stopped at 150 iterations before it converged | the five converged 20-qubit rows of `results/scaleup_exact_results.json` |

Each of these scripts carries a status note at the top of its docstring.

Every experiment threads an explicit seed through data generation, parameter initialisation and heads; result files are rewritten in place, so delete a file to recompute it.

## Hardware runs

`exp_hardware*.py` need a saved IBM Quantum account (`QiskitRuntimeService.save_account(...)`). They log backend name, calibration timestamp, transpiler seed and job IDs with every row.

## License

MIT. Please cite the paper (see `CITATION.cff`) if you use this code.
