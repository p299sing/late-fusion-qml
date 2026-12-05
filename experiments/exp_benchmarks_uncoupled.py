"""
exp_benchmarks_uncoupled.py -- the four standard datasets under UNCOUPLED fusion (S2).

exp_benchmarks.py / exp_benchmarks_ansatzB.py train only the coupled circuit and read it out
with evaluate_baselines, so their fusion column (acc_B2_mlp) is FROZEN fusion (S1) and their
Kawase column (acc_B6) is a logistic regression on an unweighted sum of frozen features.
This script trains, on the identical data, splits and preprocessing (70/30 split first, PCA and
angle scaling fitted on the train split, seeds 0-9), every model end to end:

  ref_lin   coupled circuit + linear head                    (reference, the paper's B0/B1)
  ref_mlp   coupled circuit + MLP-8 head                     (matched-head reference)
  fus       uncoupled subcircuits + MLP-8 head               (S2, uncoupled fusion)
  kawase    uncoupled subcircuits trained through a parameter-free sum of <Z_q> with a global
            scale and bias                                   (faithful Kawase baseline)
  frozen    MLP-8 on the local features of ref_lin's circuit (S1, frozen fusion; for comparison)
  sum_frozen  logistic regression on the unweighted sum of those frozen features
                                                             (what exp_benchmarks calls B6)

for both ansatz families (A: RY,RZ + CZ, trainable coupling; B: RX,RY + CNOT, coupling fixed
at pi/2) and two budgets ("paper": coupled 90 / uncoupled 120 iterations; "converged": every
model runs to L-BFGS-B's own stopping rule).  All models use the exact-gradient trainers of
lfqml/fastgrad.py, which have the same losses and initial points as lfqml/train.py.

Outputs: results/bench_uncoupled_results.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_benchmarks_uncoupled [--procs 8]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from lfqml import datasets, fastgrad as fg
from lfqml.circuits import QNNConfig
from lfqml.fusion import LogisticHead, MLPHead
from lfqml.metrics import classification_metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "bench_uncoupled_results.json")

FAMILY = {"A": dict(ansatz="A", trainable_coupling=True),
          "B": dict(ansatz="B", trainable_coupling=False, coupling_init=np.pi / 2)}
# (name, raw loader, PCA dim, (n_A, n_B, n_cuts)) -- identical to exp_benchmarks.SPECS
SPECS = [
    ("moons", lambda s: datasets.moons_raw(300, seed=s), None, (1, 1, 1)),
    ("circles", lambda s: datasets.circles_raw(300, seed=s), None, (1, 1, 1)),
    ("iris", lambda s: datasets.iris_binary_raw(), None, (2, 2, 2)),
    ("breast_cancer", lambda s: datasets.breast_cancer_raw(), 4, (2, 2, 2)),
]
SEEDS = list(range(10))
BUDGETS = {"paper": {"coupled": 90, "uncoupled": 120}, "converged": {"coupled": 5000, "uncoupled": 5000}}
HIDDEN = 8


def split(spec_i, seed):
    name, load, n_pca, _ = SPECS[spec_i]
    X, y = load(seed)
    rng = np.random.default_rng(seed)                 # identical split to exp_benchmarks
    idx = rng.permutation(len(X))
    ntr = int(0.7 * len(X))
    tr, te = idx[:ntr], idx[ntr:]
    Xtr, Xte = datasets.preprocess_split(X[tr], X[te], n_features=n_pca, seed=seed)
    return Xtr, y[tr], Xte, y[te]


def _m(y, p, prefix):
    c = classification_metrics(y, p)
    return {f"acc_{prefix}": float(c["accuracy"]), f"f1_{prefix}": float(c["f1"]), f"auc_{prefix}": float(c["auc"])}


def one_run(job):
    spec_i, family, budget, seed = job
    t0 = time.time()
    name, _, _, (nA, nB, k) = SPECS[spec_i]
    cfg = QNNConfig(nA, nB, depth=2, n_cuts=k, **FAMILY[family])
    Xtr, ytr, Xte, yte = split(spec_i, seed)
    b = BUDGETS[budget]
    row = {"dataset": name, "ansatz": family, "budget": budget, "seed": seed,
           "n_train": int(len(ytr)), "n_test": int(len(yte))}

    models = {"ref_lin": fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=b["coupled"]),
              "ref_mlp": fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="mlp", hidden=HIDDEN, maxiter=b["uncoupled"]),
              "fus": fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=HIDDEN, maxiter=b["uncoupled"]),
              "kawase": fg.train_kawase_sum(cfg, Xtr, ytr, seed=seed, maxiter=b["uncoupled"])}
    for key, m in models.items():
        row.update(_m(yte, m.predict_proba(Xte), key))
        row[f"train_acc_{key}"] = float(classification_metrics(ytr, m.predict_proba(Xtr))["accuracy"])
        row[f"nit_{key}"], row[f"converged_{key}"], row[f"loss_{key}"] = m.history["nit"], m.history["converged"], m.history["loss"]
    ref = models["ref_lin"]
    row["S_A"] = ref.cut_entropy(Xte)

    # frozen readouts of the trained coupled circuit (coupling removed, parameters unchanged)
    P_local = len(models["fus"].params)
    frozen = fg.FastModel(kind="fusion-mlp", cfg=models["fus"].cfg, params=ref.params[:P_local], head=None,
                          hidden=HIDDEN, products=False, history={})
    S_tr, S_te = frozen.features(Xtr), frozen.features(Xte)
    row.update(_m(yte, MLPHead(hidden=HIDDEN, seed=0).fit(S_tr, ytr).predict_proba(S_te), "frozen"))
    row.update(_m(yte, LogisticHead().fit(S_tr.sum(1, keepdims=True), ytr).predict_proba(S_te.sum(1, keepdims=True)),
                  "sum_frozen"))
    row["seconds"] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    jobs = [(i, fam, bud, s) for i in range(len(SPECS)) for fam in FAMILY for bud in BUDGETS for s in SEEDS]
    t0 = time.time()
    with Pool(args.procs) as pool:
        rows = pool.map(one_run, jobs, chunksize=1)
    rows.sort(key=lambda r: (r["ansatz"], r["budget"], r["dataset"], r["seed"]))
    protocol = {"seeds": SEEDS, "budgets": BUDGETS, "hidden": HIDDEN,
                "families": {"A": "RY,RZ + CZ, trainable coupling", "B": "RX,RY + CNOT, coupling fixed at pi/2"},
                "split": "70/30 permutation with default_rng(seed); PCA and angle scaling fitted on train only",
                "optimizer": "scipy L-BFGS-B with exact gradients (lfqml.fastgrad), gtol 1e-5, ftol 2.2e-9",
                "frozen_head": "lfqml.fusion.MLPHead(hidden=8, seed=0), as in lfqml.models.evaluate_baselines"}
    with open(OUT, "w") as f:
        json.dump({"protocol": protocol, "rows": rows}, f, indent=1)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {OUT}")
    for fam in FAMILY:
        for bud in BUDGETS:
            print(f"\nansatz {fam}, {bud} budgets: mean test accuracy over {len(SEEDS)} seeds")
            print(f"  {'dataset':14s} {'ref_lin':>8} {'ref_mlp':>8} {'S2 fus':>8} {'kawase':>8} {'S1 frozen':>10} {'sum_frozen':>11} {'S_A':>6}")
            for name, _, _, _ in SPECS:
                rs = [r for r in rows if r["dataset"] == name and r["ansatz"] == fam and r["budget"] == bud]
                m = lambda key: np.mean([r[key] for r in rs])
                print(f"  {name:14s} {m('acc_ref_lin'):8.3f} {m('acc_ref_mlp'):8.3f} {m('acc_fus'):8.3f} {m('acc_kawase'):8.3f} "
                      f"{m('acc_frozen'):10.3f} {m('acc_sum_frozen'):11.3f} {m('S_A'):6.3f}")


if __name__ == "__main__":
    main()
