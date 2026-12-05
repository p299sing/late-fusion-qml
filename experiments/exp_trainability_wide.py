"""
exp_trainability_wide.py -- does the gradient variance decay exponentially with width?

exp_trainability.py fits a slope to Var[d<Z_0>/dtheta] of a deep random circuit (R_Y + CZ ring,
depth 20) at 2-10 qubits.  Its last two points are nearly flat, and the circuits the paper trains
are a different object: two local blocks of depth 2 around one coupling layer, read out by local
observables.  For such shallow circuits with local costs the known behaviour is at worst
polynomial decay (Cerezo et al., Nat. Commun. 12, 1791 (2021)), not a barren plateau.  This
script measures both:

  deep_probe    the probe of exp_trainability.py (same generator and seed), extended to 16 qubits
  paper_coupled the paper's coupled circuit (ansatz A, depth 2, k = n/2 cross gates), parameters
                uniform in [-pi, pi], one random input per draw; exact gradient of <Z_0> with
                respect to every parameter (lfqml.fastgrad), 400 draws
  paper_half    the uncoupled half-width subcircuit that fusion trains, same protocol

Outputs: results/trainability_wide_results.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_trainability_wide
"""
import json
import os
from multiprocessing import Pool

import numpy as np

from lfqml import fastgrad as fg
from lfqml.circuits import QNNConfig, param_count
from experiments.exp_trainability import grad_variance, DEPTH, N_SAMPLES

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "trainability_wide_results.json")
DEEP_QUBITS = [2, 4, 6, 8, 10, 12, 14, 16]
PAPER_QUBITS = [4, 6, 8, 10, 12, 14, 16]
DRAWS = 400


def deep(n):
    return {"kind": "deep_probe", "qubits": n, "depth": DEPTH, "n_samples": N_SAMPLES,
            "grad_var": grad_variance(n, DEPTH, N_SAMPLES, seed=0)}


def paper(job):
    n, coupled = job
    half = n // 2
    cfg = QNNConfig(n_A=half, n_B=half, depth=2, n_cuts=half, trainable_coupling=True)
    rng = np.random.default_rng([n, int(coupled)])
    G = []
    for _ in range(DRAWS):
        x = rng.uniform(-np.pi / 2, np.pi / 2, (1, n))
        circ = fg.CoupledCircuit(cfg, x) if coupled else fg.ProductCircuit(cfg, x)
        theta = rng.uniform(-np.pi, np.pi, param_count(circ.cfg))

        def head(F, sl):                                   # cost = <Z_0>
            g = np.zeros_like(F); g[:, 0] = 1.0
            return float(F[0, 0]), g, 0.0
        G.append(circ.loss_grad(theta, head)[1])
    G = np.array(G)
    var = G.var(axis=0)
    sl = circ.sl
    a0, a1 = sl["pre_A"]; p0, p1 = sl["post_A"]
    return {"kind": "paper_coupled" if coupled else "paper_half", "qubits": n if coupled else half,
            "full_width": n, "draws": DRAWS,
            "grad_var_first_layer_q0": float(var[a0]),            # first R_Y on qubit 0 (before everything)
            "grad_var_pre_A_mean": float(var[a0:a1].mean()), "grad_var_post_A_mean": float(var[p0:p1].mean()),
            "grad_var_register_A_max": float(max(var[a0:a1].max(), var[p0:p1].max())),
            "grad_var_coupling": float(var[sl["coupling"][0]]) if coupled else None}


def run():
    with Pool(int(os.environ.get("LFQML_WORKERS", 6))) as pool:
        rows = pool.map(deep, DEEP_QUBITS, chunksize=1)
        rows += pool.map(paper, [(n, c) for n in PAPER_QUBITS for c in (True, False)], chunksize=1)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    d = [r for r in rows if r["kind"] == "deep_probe"]
    ns, vs = np.array([r["qubits"] for r in d]), np.array([r["grad_var"] for r in d])
    print("deep probe (depth 20): " + "  ".join(f"n={n}: {v:.2e}" for n, v in zip(ns, vs)))
    for lo, hi in ((2, 10), (2, 16), (8, 16)):
        m = (ns >= lo) & (ns <= hi)
        print(f"  log-variance slope over n = {lo}-{hi}: {np.polyfit(ns[m], np.log(vs[m]), 1)[0]:+.3f} per qubit")
    for kind in ("paper_coupled", "paper_half"):
        rs = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: " + "  ".join(f"n={r['qubits']}: pre {r['grad_var_pre_A_mean']:.2e} post {r['grad_var_post_A_mean']:.2e}" for r in rs))
    print("DONE ->", OUT)


if __name__ == "__main__":
    run()
