"""
exp_controls.py -- controls for the central fusion-versus-reconstruction comparison.

The central alpha sweep (exp_independent.py) gave the coupled reference a linear head and 90
L-BFGS-B iterations, and uncoupled fusion an MLP head and 120 iterations, with finite-difference
gradients; one test set of 70 points per seed resolves accuracy in steps of 0.014.  This script
removes each of those asymmetries in turn, using the exact-gradient trainers of lfqml/fastgrad.py
(same models, losses and initial points as lfqml/train.py):

  budgets    "paper"      coupled 90 / fusion 120 iterations   (replicates the published protocol)
             "converged"  every model runs until L-BFGS-B stops on its own criterion
                          (gtol 1e-5, ftol 2.2e-9; cap 5000 iterations); nit, the final loss and the
                          final gradient norm are stored for every model
  reference  ref_lin      coupled circuit + its own linear head            (the paper's B0/B1)
             ref_mlp      coupled circuit + MLP-8 head, trained end to end (matched head)
             ref_q1       MLP-8 on [coupled features ++ frozen local features] of ref_lin (dial at Q=1)
  fusion     fus          uncoupled subcircuits + MLP-8                    (the paper's S2)
             fus_prod     the same, head input extended by the classical products <Z_a><Z_b>
             frozen       MLP-8 on the local features of ref_lin's circuit (the paper's S1)
             frozen_prod  the same with the classical products appended
  data       "paper"      synthetic_partition(alpha, 2, 2, 220, seed): 150 train / 70 test, seeds 0-19
             "large_test" the same generator and training size, 2000 test points, seeds 0-49

  family     --ansatz A   RY,RZ + CZ, trainable coupling (default)
             --ansatz B   RX,RY + CNOT, coupling fixed at pi/2 (the second circuit family)

Outputs: results/controls_results.json (ansatz A), results/controls_ansatzB_results.json (ansatz B)
         (analysis: experiments/analyze_controls.py -> results/controls_summary.json)
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_controls [--procs 8] [--ansatz B]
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
from lfqml.circuits import QNNConfig, coupling_angle
from lfqml.fusion import MLPHead, cross_products
from lfqml.metrics import classification_metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "controls_results.json")

FAMILY = {"A": dict(ansatz="A", trainable_coupling=True),
          "B": dict(ansatz="B", trainable_coupling=False, coupling_init=np.pi / 2)}
ALPHAS = [0.25, 0.5, 0.75, 1.0]
DATA = {"paper": {"n_samples": 220, "n_train": 150, "seeds": list(range(20))},
        "large_test": {"n_samples": 2150, "n_train": 150, "seeds": list(range(50))}}
BUDGETS = {"paper": {"coupled": 90, "fusion": 120}, "converged": {"coupled": 5000, "fusion": 5000}}
HIDDEN = 8


def _acc(y, p):
    return float(classification_metrics(y, p)["accuracy"])


def _fit_stats(m, Xtr, ytr, Xte, yte, prefix):
    h = m.history
    return {f"acc_{prefix}": _acc(yte, m.predict_proba(Xte)), f"train_acc_{prefix}": _acc(ytr, m.predict_proba(Xtr)),
            f"loss_{prefix}": h["loss"], f"nit_{prefix}": h["nit"], f"converged_{prefix}": h["converged"],
            f"grad_inf_{prefix}": h["grad_inf"]}


def one_run(job):
    data, budget, alpha, seed, family = job
    t0 = time.time()
    d, b = DATA[data], BUDGETS[budget]
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, **FAMILY[family])
    X, y = datasets.synthetic_partition(alpha, 2, 2, n_samples=d["n_samples"], seed=seed)
    ntr = d["n_train"]
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    row = {"ansatz": family, "data": data, "budget": budget, "alpha": alpha, "seed": seed, "n_test": int(len(yte))}

    ref = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=b["coupled"])
    row.update(_fit_stats(ref, Xtr, ytr, Xte, yte, "ref_lin"))
    row["S_A"] = ref.cut_entropy(Xte[:200])
    phi = coupling_angle(cfg, ref.params)
    row["coupling_angle"], row["abs_sin_phi"] = float(phi), float(abs(np.sin(phi)))

    refm = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="mlp", hidden=HIDDEN, maxiter=b["fusion"])
    row.update(_fit_stats(refm, Xtr, ytr, Xte, yte, "ref_mlp"))

    fus = fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=HIDDEN, maxiter=b["fusion"])
    row.update(_fit_stats(fus, Xtr, ytr, Xte, yte, "fus"))
    fusp = fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=HIDDEN, products=True, maxiter=b["fusion"])
    row.update(_fit_stats(fusp, Xtr, ytr, Xte, yte, "fus_prod"))

    # readouts of the trained coupled circuit ref_lin: frozen fusion (S1), with and without the
    # classical cross-register products, and the dial endpoint Q=1 with the fusion head
    frozen_circ = fg.FastModel(kind="fusion-mlp", cfg=fg.ProductCircuit(cfg, Xtr[:1]).cfg,
                               params=ref.params[:len(fus.params)], head=None, hidden=HIDDEN, products=False, history={})
    S_tr, S_te = frozen_circ.features(Xtr), frozen_circ.features(Xte)
    F_tr, F_te = ref.features(Xtr), ref.features(Xte)
    for name, (A_tr, A_te) in {"frozen": (S_tr, S_te),
                               "frozen_prod": (cross_products(S_tr, 2, 2), cross_products(S_te, 2, 2)),
                               "ref_q1": (np.hstack([F_tr, S_tr]), np.hstack([F_te, S_te]))}.items():
        head = MLPHead(hidden=HIDDEN, seed=seed).fit(A_tr, ytr)
        row[f"acc_{name}"] = _acc(yte, head.predict_proba(A_te))
    row["seconds"] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--ansatz", choices=sorted(FAMILY), default="A",
                    help="A: RY,RZ + CZ, trainable coupling (default); B: RX,RY + CNOT, coupling fixed at pi/2")
    args = ap.parse_args()
    out = OUT if args.ansatz == "A" else OUT.replace("controls_results", f"controls_ansatz{args.ansatz}_results")
    jobs = [(data, budget, a, s, args.ansatz) for data in DATA for budget in BUDGETS for a in ALPHAS
            for s in DATA[data]["seeds"]]
    protocol = {"alphas": ALPHAS, "data": DATA, "budgets": BUDGETS, "hidden": HIDDEN,
                "cfg": {"n_A": 2, "n_B": 2, "depth": 2, "n_cuts": 2, "ansatz": args.ansatz,
                        "trainable_coupling": bool(FAMILY[args.ansatz]["trainable_coupling"])},
                "optimizer": "scipy L-BFGS-B with exact gradients (lfqml.fastgrad), gtol 1e-5, ftol 2.2e-9",
                "frozen_heads": "lfqml.fusion.MLPHead(hidden=8, seed=seed) on features of the ref_lin circuit"}
    rows, t0 = [], time.time()
    with Pool(args.procs) as pool:
        for r in pool.imap_unordered(one_run, jobs, chunksize=2):
            rows.append(r)
            if len(rows) % 40 == 0:
                print(f"[{len(rows)}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["data"], r["budget"], r["alpha"], r["seed"]))
    with open(out, "w") as f:
        json.dump({"protocol": protocol, "rows": rows}, f, indent=1)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {out}")
    for data in DATA:
        for budget in BUDGETS:
            print(f"\n{data} data, {budget} budgets (mean test accuracy; fraction converged ref_lin/fus)")
            for a in ALPHAS:
                rs = [r for r in rows if r["data"] == data and r["budget"] == budget and r["alpha"] == a]
                m = lambda k: np.mean([r[k] for r in rs])
                print(f"  alpha={a:4.2f} ref_lin {m('acc_ref_lin'):.3f} ref_mlp {m('acc_ref_mlp'):.3f} ref_q1 {m('acc_ref_q1'):.3f} | "
                      f"fus {m('acc_fus'):.3f} fus_prod {m('acc_fus_prod'):.3f} | frozen {m('acc_frozen'):.3f} "
                      f"frozen_prod {m('acc_frozen_prod'):.3f} | conv {m('converged_ref_lin'):.2f}/{m('converged_fus'):.2f} "
                      f"nit {m('nit_ref_lin'):.0f}/{m('nit_fus'):.0f}")


if __name__ == "__main__":
    main()
