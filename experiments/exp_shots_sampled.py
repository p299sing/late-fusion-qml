"""
exp_shots_sampled.py -- the finite-shot comparison with SAMPLED circuits and the UNCOUPLED model.

exp_shots.py / exp_shots_total.py read out frozen fusion (S1) and add Gaussian noise of standard
deviation gamma/sqrt(shots) (reconstruction) and 1/sqrt(shots) (fusion) to exact test features,
with both heads trained on exact features.  Here nothing is assumed about the noise:

  * every circuit is sampled.  Fusion measures the two subcircuits in the Z basis (2 circuits
    per input); reconstruction runs the 2 * 6^k = 72 subexperiments of the physical
    quasiprobability decomposition (qiskit-addon-cutting) of the trained coupled circuit.  Shots
    are drawn from the exact outcome distribution of each circuit
    (qdial_physical.PhysicalCutter.outcome_tables), which is equivalent to an ideal sampler and
    keeps the correlations between observables read from the same shots.
  * the fusion model is uncoupled fusion (S2), trained end to end; frozen fusion (S1) is kept
    for comparison with the earlier figure.
  * heads are evaluated twice: trained on exact features ("exact"), and refitted on training
    features sampled at the same budget ("aware").

Two budgets, per input:
  per_circuit  s shots for every executed circuit (2 s for fusion, 72 s for reconstruction);
               reconstruction uses the library's estimator sum_i a_i * mean_A,i * mean_B,i.
  total        B shots in all.  Fusion: B/2 per subcircuit.  Reconstruction: the standard
               Monte-Carlo estimator -- B/2 term draws with probability |a_i|/kappa^k, one shot of
               the A- and one of the B-subexperiment per draw, estimate kappa^k * mean(sign * o_A * o_B).

Data, split and preprocessing as exp_shots.py (Breast-Cancer, PCA-4, 2+2 qubits, 2 cuts,
10 seeds, 30 sampling trials).  Models use the exact-gradient trainers, run to convergence.

Outputs: results/shots_sampled_results.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_shots_sampled [--procs 10]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from lfqml import datasets, fastgrad as fg
from lfqml.circuits import QNNConfig, default_observables, coupling_angle
from lfqml.fusion import LogisticHead, MLPHead
from lfqml.metrics import classification_metrics
from lfqml.qdial_physical import PhysicalCutter

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "shots_sampled_results.json")

PER_CIRCUIT = [32, 100, 300, 1000, 3000, 10000, 30000]
TOTALS = [72, 200, 640, 2000, 6400, 20000, 64000, 200000]
TRIALS = 30
SEEDS = list(range(10))
HIDDEN = 8


def _acc(y, p):
    return float(classification_metrics(y, p)["accuracy"])


def _local_probs(model_cfg, params, X):
    """Exact Z-basis outcome distributions of the two uncoupled subcircuits: (N, 2^nA), (N, 2^nB)."""
    circ = fg.ProductCircuit(model_cfg, X)
    psiA, psiB, _ = circ._forward(circ._unitaries(params)[1])
    return np.abs(psiA) ** 2, np.abs(psiB) ** 2, circ.ZA, circ.ZB


def _sample_local(pA, pB, ZA, ZB, shots, rng):
    """<Z_q> estimates from `shots` Z-basis shots of each subcircuit."""
    cA = rng.multinomial(shots, pA / pA.sum(1, keepdims=True))
    cB = rng.multinomial(shots, pB / pB.sum(1, keepdims=True))
    return np.hstack([cA @ ZA.T, cB @ ZB.T]) / shots


def _sample_recon_per_circuit(tab, coeffs, shots, rng):
    """Library estimator: every subexperiment gets `shots` shots; F_o = sum_i a_i mean_A mean_B."""
    PA, VA, PB, VB = tab
    EA = rng.multinomial(shots, PA) @ VA.T / shots            # (N, terms, obs)
    EB = rng.multinomial(shots, PB) @ VB.T / shots
    return np.einsum("i,nio,nio->no", coeffs, EA, EB)


def _sample_recon_total(tab, coeffs, budget, rng):
    """Monte-Carlo estimator at a total budget: budget/2 term draws ~ |a_i|/kappa, one A- and one
    B-shot each; F_o = kappa * mean(sign(a_i) o_A o_B)."""
    PA, VA, PB, VB = tab
    N, T, _ = PA.shape
    pairs = max(1, budget // 2)
    w = np.abs(coeffs); kappa = w.sum()
    n_i = rng.multinomial(pairs, w / kappa, size=N)             # (N, terms)
    joint = (PA[:, :, :, None] * PB[:, :, None, :]).reshape(N, T, -1)
    J = rng.multinomial(n_i, joint / joint.sum(-1, keepdims=True))  # (N, terms, outA*outB)
    val = (VA[:, :, None] * VB[:, None, :]).reshape(VA.shape[0], -1)  # (obs, outA*outB)
    return kappa / pairs * np.einsum("i,nij,oj->no", np.sign(coeffs), J, val)


def one_seed(seed):
    t0 = time.time()
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2)
    X, y = datasets.breast_cancer_raw()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)); ntr = int(0.7 * len(X))
    tr, te = idx[:ntr], idx[ntr:]
    Xtr, Xte = datasets.preprocess_split(X[tr], X[te], n_features=4, seed=seed)
    ytr, yte = y[tr], y[te]

    ref = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=5000)
    fus = fg.train_fusion(cfg, Xtr, ytr, seed=seed, hidden=HIDDEN, maxiter=5000)
    P_local = len(fus.params)

    # exact features and the heads trained on them
    F_tr, F_te = ref.features(Xtr), ref.features(Xte)                      # coupled (= exact reconstruction)
    S2_tr, S2_te = fus.features(Xtr), fus.features(Xte)                    # uncoupled fusion
    loc = {"S2": (fus.cfg, fus.params), "S1": (fus.cfg, ref.params[:P_local])}
    probs = {k: {"tr": _local_probs(c, p, Xtr), "te": _local_probs(c, p, Xte)} for k, (c, p) in loc.items()}
    S1_tr = np.hstack([probs["S1"]["tr"][0] @ probs["S1"]["tr"][2].T, probs["S1"]["tr"][1] @ probs["S1"]["tr"][3].T])
    S1_te = np.hstack([probs["S1"]["te"][0] @ probs["S1"]["te"][2].T, probs["S1"]["te"][1] @ probs["S1"]["te"][3].T])
    head_S1 = MLPHead(hidden=HIDDEN, seed=seed).fit(S1_tr, ytr)
    exact = {"acc_recon": _acc(yte, ref.predict_proba_from_features(F_te)),
             "acc_S2": _acc(yte, fus.predict_proba_from_features(S2_te)),
             "acc_S1": _acc(yte, head_S1.predict_proba(S1_te))}

    # physical QPD of the trained coupled circuit: outcome tables of all 72 subexperiments
    cutter = PhysicalCutter(cfg, ref.params, default_observables(cfg))
    coeffs = cutter.coeffs

    def tables(Xs):
        tabs = [cutter.outcome_tables(x) for x in Xs]
        return (np.array([t["A"][0] for t in tabs]), tabs[0]["A"][1], np.array([t["B"][0] for t in tabs]), tabs[0]["B"][1])
    tab_tr, tab_te = tables(Xtr), tables(Xte)
    recon_err = float(np.max(np.abs(np.einsum("i,nio,nio->no", coeffs, tab_te[0] @ tab_te[1].T, tab_te[2] @ tab_te[3].T) - F_te)))
    assert recon_err < 1e-9, recon_err                                       # the QPD reproduces the coupled features

    rows = []
    for mode, levels in (("per_circuit", PER_CIRCUIT), ("total", TOTALS)):
        for level in levels:
            nrng = np.random.default_rng([seed, level, 0 if mode == "per_circuit" else 1])
            s_f = level if mode == "per_circuit" else max(1, level // 2)     # shots per fusion circuit
            rec = (lambda tab: _sample_recon_per_circuit(tab, coeffs, level, nrng)) if mode == "per_circuit" else \
                (lambda tab: _sample_recon_total(tab, coeffs, level, nrng))
            # noise-aware heads: refit on one sampled realisation of the training features
            aw_rec = LogisticHead().fit(rec(tab_tr), ytr)
            aw = {k: MLPHead(hidden=HIDDEN, seed=seed).fit(_sample_local(*probs[k]["tr"], s_f, nrng), ytr) for k in ("S2", "S1")}
            acc = {k: [] for k in ("recon_exact", "recon_aware", "S2_exact", "S2_aware", "S1_exact", "S1_aware")}
            err_rec, err_fus = [], []
            for _ in range(TRIALS):
                Fn = rec(tab_te)
                acc["recon_exact"].append(_acc(yte, ref.predict_proba_from_features(Fn)))
                acc["recon_aware"].append(_acc(yte, aw_rec.predict_proba(Fn)))
                err_rec.append(np.mean(np.abs(Fn - F_te)))
                Sn = _sample_local(*probs["S2"]["te"], s_f, nrng)
                acc["S2_exact"].append(_acc(yte, fus.predict_proba_from_features(Sn)))
                acc["S2_aware"].append(_acc(yte, aw["S2"].predict_proba(Sn)))
                err_fus.append(np.mean(np.abs(Sn - S2_te)))
                Sn1 = _sample_local(*probs["S1"]["te"], s_f, nrng)
                acc["S1_exact"].append(_acc(yte, head_S1.predict_proba(Sn1)))
                acc["S1_aware"].append(_acc(yte, aw["S1"].predict_proba(Sn1)))
            rows.append({"seed": seed, "mode": mode, "level": level,
                         "fusion_shots_total": 2 * s_f,
                         "recon_shots_total": 72 * level if mode == "per_circuit" else 2 * max(1, level // 2),
                         **{f"acc_{k}": float(np.mean(v)) for k, v in acc.items()},
                         "feature_mae_recon": float(np.mean(err_rec)), "feature_mae_fusion": float(np.mean(err_fus))})
    phi = float(coupling_angle(cfg, ref.params))
    info = {"seed": seed, "coupling_angle": phi, "kappa_k": float(np.abs(coeffs).sum()),
            "kappa_formula": float((1 + 2 * abs(np.sin(phi))) ** 2), "n_terms": int(len(coeffs)), "n_circuits": int(2 * len(coeffs)),
            "nit_ref": ref.history["nit"], "nit_fus": fus.history["nit"], "converged": bool(ref.history["converged"] and fus.history["converged"]),
            "S_A": ref.cut_entropy(Xte), **{f"exact_{k}": v for k, v in exact.items()}, "seconds": time.time() - t0}
    print(f"seed {seed}: exact recon {exact['acc_recon']:.3f} S2 {exact['acc_S2']:.3f} S1 {exact['acc_S1']:.3f} "
          f"kappa^k {info['kappa_k']:.2f} [{info['seconds']:.0f}s]", flush=True)
    return info, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    args = ap.parse_args()
    with Pool(args.procs) as pool:
        res = pool.map(one_seed, SEEDS, chunksize=1)
    infos = [r[0] for r in res]
    rows = [x for r in res for x in r[1]]
    protocol = {"dataset": "Breast-Cancer PCA-4, 70/30, preprocessing fitted on train", "seeds": SEEDS, "trials": TRIALS,
                "per_circuit_shots": PER_CIRCUIT, "total_shots": TOTALS, "fusion_circuits": 2, "recon_circuits": 72,
                "heads": "exact = trained on exact features; aware = refitted on training features sampled at the same budget",
                "sampling": "multinomial draws from the exact outcome distribution of every circuit"}
    with open(OUT, "w") as f:
        json.dump({"protocol": protocol, "models": infos, "rows": rows}, f, indent=1)
    m = lambda mode, level, key: np.mean([r[key] for r in rows if r["mode"] == mode and r["level"] == level])
    print(f"\nexact features: recon {np.mean([i['exact_acc_recon'] for i in infos]):.3f}  S2 {np.mean([i['exact_acc_S2'] for i in infos]):.3f}"
          f"  S1 {np.mean([i['exact_acc_S1'] for i in infos]):.3f}; kappa^k {np.mean([i['kappa_k'] for i in infos]):.2f}")
    for mode, levels in (("per_circuit", PER_CIRCUIT), ("total", TOTALS)):
        print(f"\n{mode}:   level | recon exact/aware | S2 exact/aware | S1 exact/aware | feature MAE recon/fusion")
        for level in levels:
            print(f"  {level:7d} | {m(mode, level, 'acc_recon_exact'):.3f} / {m(mode, level, 'acc_recon_aware'):.3f} | "
                  f"{m(mode, level, 'acc_S2_exact'):.3f} / {m(mode, level, 'acc_S2_aware'):.3f} | "
                  f"{m(mode, level, 'acc_S1_exact'):.3f} / {m(mode, level, 'acc_S1_aware'):.3f} | "
                  f"{m(mode, level, 'feature_mae_recon'):.3f} / {m(mode, level, 'feature_mae_fusion'):.3f}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
