"""
exp_qiskit_fixed.py -- the library check at FIXED shots, with the overhead measured.

exp_qiskit.py changes three things with k (shots per subexperiment 100k/100k/100k/20k/4k, seeds
3/3/3/2/1) and its "overhead" is the product of the library's per-gate constants
(qiskit_cut.reconstruct_via_qiskit returns prod(b.overhead)), i.e. a number the library REPORTS.
Here the same circuits (same generator and seeds as exp_qiskit.py, k = 1..5 cuts at phi = pi/2) are
cut with qiskit-addon-cutting and the sampling cost is MEASURED from repeated finite-shot
reconstructions, with 3 seeds at every k:

  fixed_shots   every one of the 2 * 6^k subexperiments gets the same number of shots (4000);
                the library's estimator sum_i a_i mean_A,i mean_B,i is evaluated 200 times.
  measured overhead = Var[estimate] * (total shots) / (1 - <O>^2): the variance of the
                reconstruction relative to estimating the same observable directly from the same
                number of shots of the uncut circuit.

Shots are drawn from the exact outcome distribution of every subexperiment the library generates
(qdial_physical.outcome_tables_from), which is an ideal sampler; exp_qiskit.py remains the check
through the Aer sampler.

Outputs: results/qiskit_fixed_results.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_qiskit_fixed
"""
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from qiskit.quantum_info import PauliList
from qiskit_addon_cutting import partition_problem, generate_cutting_experiments

from lfqml.qiskit_cut import build_qnn_circuit, exact_expectations, _param_count
from lfqml.qdial_physical import outcome_tables_from
from experiments.exp_qiskit import obs_for

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "qiskit_fixed_results.json")
SPECS = [(1, 3), (2, 3), (3, 3), (4, 4), (5, 5)]        # (cuts, half width), as exp_qiskit.py
SEEDS = [0, 1, 2]
SHOTS = 4000                                            # per subexperiment, every k
REPEATS = 200


def one(job):
    k, half, seed = job
    t0 = time.time()
    nA = nB = half
    rng = np.random.default_rng(seed)                    # identical circuits to exp_qiskit.py
    params = rng.uniform(-1, 1, _param_count(nA, nB, 1))
    x = rng.uniform(-1, 1, nA + nB)
    qc, labels = build_qnn_circuit(nA, nB, 1, k, params, phi=np.pi / 2, x=x)
    observables = obs_for(nA, nB, k)
    exact = exact_expectations(qc, observables)
    pp = partition_problem(circuit=qc, partition_labels=labels, observables=PauliList(observables))
    reported = float(np.prod([b.overhead for b in pp.bases]))
    sub, coefficients = generate_cutting_experiments(pp.subcircuits, pp.subobservables, num_samples=np.inf)
    a = np.array([c[0] for c in coefficients], dtype=float)
    tabs = outcome_tables_from(sub, pp.subobservables)
    (PA, VA), (PB, VB) = tabs["A"], tabs["B"]
    recon_exact = np.einsum("i,io,io->o", a, PA @ VA.T, PB @ VB.T)
    assert np.max(np.abs(recon_exact - exact)) < 1e-9
    srng = np.random.default_rng([seed, k])
    PA, PB = PA / PA.sum(1, keepdims=True), PB / PB.sum(1, keepdims=True)
    est = np.empty((REPEATS, len(observables)))
    for r in range(REPEATS):
        EA = srng.multinomial(SHOTS, PA) @ VA.T / SHOTS
        EB = srng.multinomial(SHOTS, PB) @ VB.T / SHOTS
        est[r] = np.einsum("i,io,io->o", a, EA, EB)
    total = 2 * len(a) * SHOTS
    var = est.var(axis=0, ddof=1)
    return {"n_cuts": k, "qubits": 2 * half, "seed": seed, "n_terms": int(len(a)), "n_circuits": int(2 * len(a)),
            "shots_per_subexperiment": SHOTS, "total_shots": int(total), "repeats": REPEATS,
            "overhead_reported": reported, "kappa_1norm": float(np.abs(a).sum()),
            "exact": exact.tolist(), "bias": (est.mean(0) - exact).tolist(), "std": np.sqrt(var).tolist(),
            "mean_abs_error": float(np.mean(np.abs(est - exact))),
            "max_abs_error_mean": float(np.mean(np.max(np.abs(est - exact), axis=1))),
            "overhead_measured": (var * total / (1 - exact ** 2)).tolist(),
            "overhead_measured_mean": float(np.mean(var * total / (1 - exact ** 2))),
            "seconds": time.time() - t0}


def run():
    jobs = [(k, half, s) for k, half in SPECS for s in SEEDS]
    with Pool(int(os.environ.get("LFQML_WORKERS", 5))) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"{'k':>2} {'circuits':>8} {'total shots':>12} {'reported 9^k':>12} {'measured/9^k':>13} {'mean |err|':>10} {'max |err|':>10}")
    for k, _ in SPECS:
        rs = [r for r in rows if r["n_cuts"] == k]
        m = lambda key: np.mean([r[key] for r in rs])
        print(f"{k:2d} {rs[0]['n_circuits']:8d} {rs[0]['total_shots']:12d} {rs[0]['overhead_reported']:12.0f} "
              f"{m('overhead_measured_mean') / 9 ** k:13.3f} {m('mean_abs_error'):10.4f} {m('max_abs_error_mean'):10.4f}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    run()
