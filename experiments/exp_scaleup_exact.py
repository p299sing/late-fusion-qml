"""
exp_scaleup_exact.py -- the uncut reference at 12-20 qubits with exact gradients.

exp_scaleup.py trained the uncut reference with finite-difference gradients, which is why it
stopped at 12 qubits (35 iterations) and 14 qubits (150 iterations) and why no reference existed
at 16 and 20 qubits.  That limit belonged to the trainer, not to the model: with the reverse-mode
gradients of lfqml/fastgrad.py one loss-and-gradient evaluation of the coupled circuit costs
0.1 s at 12 qubits, about 1 s at 16 and about 30 s at 20 (8 threads).  This script retrains, on the
data and splits of exp_scaleup.py / exp_scaleup14.py (synthetic_partition(alpha=0.3), 70/30):

  ref_lin  coupled circuit with k = n/2 cross gates + linear head        (the uncut reference)
  ref_mlp  the same circuit with the MLP head of fusion (n <= 16 only)   (matched head)
  fus      uncoupled half-width subcircuits + MLP (hidden = 8 + n/2)     (uncoupled fusion)
  fus_prod fusion with the classical cross-register products appended
  mlp      classical MLP (32,16) on the raw features, same samples       (classical anchor)

Every model runs until L-BFGS-B stops on its own criterion, except where --cap limits the
reference (20 qubits); the iteration count, final loss, gradient norm and convergence flag are
stored for every model.  Each run is scored twice: on the 48-60 test points of the original
split (acc_*) and on 2000 further points of the same task (acc_*_big, drawn by
datasets.synthetic_partition_with_extra), because one test point of the original split is
worth 0.017-0.021 of accuracy.

A second block ("--sample-sizes") asks whether the accuracies at 12 and 16 qubits are limited
by the number of training samples: one pool is drawn per seed, the models are trained on its first
112 / 336 / 1008 points and scored on a common held-out set of 2000 (k = n/2 cross gates; the
coupled reference is included at 12 qubits, and at 16 qubits for 112 training points).  Wider
registers can be added with --size-widths (20 qubits at 1008 points takes hours per seed).

Outputs: results/scaleup_exact_results.json (appended run by run; safe to resume)
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_scaleup_exact --widths 12 14 16
      OMP_NUM_THREADS=1 python -m experiments.exp_scaleup_exact --widths 20 --seeds 0 --cap 150 --threads 5
          (stored rows: one such process per seed 0, 1, 2, about 1.5 h each; the reference stops at
           the cap with converged_ref_lin = False, so these rows support no equivalence claim)
      OMP_NUM_THREADS=1 python -m experiments.exp_scaleup_exact --sample-sizes
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import fcntl
import json
import time
from multiprocessing import Pool

import numpy as np
from sklearn.neural_network import MLPClassifier

from lfqml import datasets, fastgrad as fg
from lfqml.circuits import QNNConfig
from lfqml.metrics import classification_metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "scaleup_exact_results.json")
ALPHA = 0.3
# width -> (cut counts, seeds, n_samples): the configurations of exp_scaleup.py / exp_scaleup14.py
WIDTHS = {12: ([1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4], 200), 14: ([1, 4, 7], [0, 1, 2], 200),
          16: ([8], [0, 1, 2, 3, 4], 160), 20: ([10], [0, 1, 2, 3, 4], 160)}
TRAIN_SIZES, N_TEST, N_BIG = [112, 336, 1008], 2000, 2000


def _acc(y, p):
    return float(classification_metrics(y, p)["accuracy"])


def _proba(m, X, threads=1):
    if m.kind.startswith("coupled"):
        chunk = 1 if m.cfg.n >= 20 else None
        return m.predict_proba_from_features(fg.CoupledCircuit(m.cfg, X, chunk=chunk, workers=threads).features(m.params))
    return m.predict_proba(X)


def _stats(m, Xtr, ytr, Xte, yte, key, big=None, threads=1):
    h = m.history
    out = {f"acc_{key}": _acc(yte, _proba(m, Xte, threads)), f"train_acc_{key}": _acc(ytr, _proba(m, Xtr, threads)),
           f"loss_{key}": h["loss"], f"nit_{key}": h["nit"], f"converged_{key}": h["converged"],
           f"grad_inf_{key}": h["grad_inf"], f"seconds_{key}": h["seconds"]}
    if big is not None:
        out[f"acc_{key}_big"] = _acc(big[1], _proba(m, big[0], threads))
    return out


def _append(row):
    """Append one row under a file lock (several processes write to the same file)."""
    with open(OUT + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = json.load(open(OUT)) if os.path.exists(OUT) else []
        rows.append(row)
        with open(OUT, "w") as f:
            json.dump(rows, f, indent=1)


def one_run(job):
    n, k, seed, cap, threads = job
    half = n // 2
    nsamp = WIDTHS[n][2]
    cfg = QNNConfig(n_A=half, n_B=half, depth=2, n_cuts=k, trainable_coupling=True)
    X, y, Xbig, ybig = datasets.synthetic_partition_with_extra(ALPHA, half, half, nsamp, n_extra=N_BIG, seed=seed)
    X0, y0 = datasets.synthetic_partition(ALPHA, half, half, nsamp, seed=seed)
    assert np.array_equal(X, X0) and np.array_equal(y, y0)          # the published instance, unchanged
    big = (Xbig, ybig)
    ntr = int(0.7 * nsamp)
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    row = {"block": "reference", "qubits": n, "n_cuts": k, "seed": seed, "n_train": ntr, "n_test": nsamp - ntr,
           "n_big": N_BIG, "cap": cap, "recon_overhead_9k": float(9 ** k),
           "recon_overhead_joint": float((2 ** (k + 1) - 1) ** 2)}
    fus = fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=8 + half, maxiter=5000)
    row.update(_stats(fus, Xtr, ytr, Xte, yte, "fus", big))
    fusp = fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=8 + half, products=True, maxiter=5000)
    row.update(_stats(fusp, Xtr, ytr, Xte, yte, "fus_prod", big))
    mlp = MLPClassifier((32, 16), max_iter=1500, random_state=seed).fit(Xtr, ytr)
    row["acc_mlp"], row["acc_mlp_big"] = float(mlp.score(Xte, yte)), float(mlp.score(Xbig, ybig))

    chunk = 1 if n >= 20 else None
    t0, ticks = time.time(), []
    ref = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=cap, chunk=chunk, workers=threads,
                           callback=(lambda xk: (ticks.append(time.time() - t0),
                                                 print(f"  n={n} seed={seed} it {len(ticks)} {ticks[-1] / 60:.1f} min", flush=True)
                                                 if len(ticks) % 10 == 0 else None)) if n >= 20 else None)
    row.update(_stats(ref, Xtr, ytr, Xte, yte, "ref_lin", big, threads))
    row["S_A"] = ref.cut_entropy(Xte)
    row["coupling_angle"] = float(ref.params[-1])
    if n <= 16:
        refm = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="mlp", hidden=8 + half, maxiter=cap,
                                chunk=chunk, workers=threads)
        row.update(_stats(refm, Xtr, ytr, Xte, yte, "ref_mlp", big, threads))
    _append(row)
    print(f"n={n} k={k} seed={seed}: ref_lin {row['acc_ref_lin']:.3f}/{row['acc_ref_lin_big']:.3f} (nit {row['nit_ref_lin']}, "
          f"conv {row['converged_ref_lin']}, {row['seconds_ref_lin'] / 60:.1f} min) fus {row['acc_fus']:.3f}/{row['acc_fus_big']:.3f} "
          f"fus_prod {row['acc_fus_prod']:.3f}/{row['acc_fus_prod_big']:.3f} mlp {row['acc_mlp']:.3f}/{row['acc_mlp_big']:.3f} "
          f"S_A {row['S_A']:.2f}", flush=True)
    return row


def one_size(job):
    n, seed = job
    half = n // 2
    cfg = QNNConfig(n_A=half, n_B=half, depth=2, n_cuts=half, trainable_coupling=True)
    X, y = datasets.synthetic_partition(ALPHA, half, half, max(TRAIN_SIZES) + N_TEST, seed=seed)
    Xte, yte = X[max(TRAIN_SIZES):], y[max(TRAIN_SIZES):]
    out = []
    for ntr in TRAIN_SIZES:
        Xtr, ytr = X[:ntr], y[:ntr]
        row = {"block": "sample_size", "qubits": n, "seed": seed, "n_train": ntr, "n_test": N_TEST}
        row.update(_stats(fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=8 + half, maxiter=5000), Xtr, ytr, Xte, yte, "fus"))
        row.update(_stats(fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=8 + half, products=True, maxiter=5000),
                          Xtr, ytr, Xte, yte, "fus_prod"))
        row["acc_mlp"] = float(MLPClassifier((32, 16), max_iter=1500, random_state=seed).fit(Xtr, ytr).score(Xte, yte))
        if n == 12 or (n == 16 and ntr == 112):
            row.update(_stats(fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=5000), Xtr, ytr, Xte, yte, "ref_lin"))
        _append(row)
        out.append(row)
        print(f"n={n} seed={seed} n_train={ntr}: fus {row['acc_fus']:.3f} fus_prod {row['acc_fus_prod']:.3f} mlp {row['acc_mlp']:.3f}"
              + (f" ref_lin {row['acc_ref_lin']:.3f}" if "acc_ref_lin" in row else ""), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="*", default=[])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--cap", type=int, default=5000, help="iteration cap of the coupled reference")
    ap.add_argument("--threads", type=int, default=1, help="threads inside one reference evaluation")
    ap.add_argument("--procs", type=int, default=6, help="runs in parallel")
    ap.add_argument("--sample-sizes", action="store_true")
    ap.add_argument("--size-widths", type=int, nargs="*", default=[12, 16], help="widths of the sample-size block")
    args = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        done = {(r["qubits"], r.get("n_cuts"), r["seed"], r.get("n_train")) for r in json.load(open(OUT))}
    if args.sample_sizes:
        jobs = [(n, s) for n in args.size_widths for s in range(5)
                if not all((n, None, s, t) in done for t in TRAIN_SIZES)]
        with Pool(min(args.procs, max(1, len(jobs)))) as pool:
            pool.map(one_size, jobs, chunksize=1)
    jobs = [(n, k, s, args.cap, args.threads) for n in args.widths for k in WIDTHS[n][0]
            for s in (args.seeds if args.seeds is not None else WIDTHS[n][1])
            if (n, k, s, int(0.7 * WIDTHS[n][2])) not in done]
    if jobs:
        procs = 1 if args.threads > 1 else min(args.procs, len(jobs))
        with Pool(procs) as pool:
            pool.map(one_run, jobs, chunksize=1)
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
