"""
exp_marshall.py -- W5: head-to-head with Marshall-style LEARNED truncated reconstruction.

Marshall, Gyurik, Dunjko (Quantum 7, 1078 (2023), arXiv:2203.13739) cut a large circuit
and LEARN a truncated subset of the reconstruction sum, trained jointly through the cut.
Faithful analog on our machinery:

  * circuit trained JOINTLY through the cut (the same trained coupled circuit tq as B0);
  * readout keeps the top-T reconstruction terms by coefficient mass and LEARNS a weight
    per (term, observable) on the actual truncated-sum summands
    Re[ c*_nu c_mu <A_nu|O_A|A_mu><B_nu|O_B|B_mu> ]  -- with all-ones weights this IS the
    truncated sum, so the learned readout dominates the fixed truncation by construction;
  * compared against our Q-dial readout at the MATCHED subexperiment budget (n_subexp=T),
    and against pure fusion (T=0 gives the fusion features only).

  * head control (December 2026): the truncation is also given the dial's MLP-8 head, without
    and with the raw fusion features (acc_marshall_mlp, acc_marshall_raw_mlp); the dial point
    used at each budget is stored (qdial_n_subexp, qdial_Q) -- at T = 1 it is often Q = 0,
    i.e. the fusion features alone.

Sweep: alpha in {0, 0.5, 0.75, 1.0} x 10 seeds x budgets T in {1, 2, 4, 8, 16(all)}.
Outputs: results/marshall_results.json
Run:  python -m experiments.exp_marshall
"""
import json
import os
import numpy as np

from lfqml.circuits import QNNConfig
from lfqml import datasets, cutting, qsim
from lfqml.circuits import prepare
from lfqml.train import train_qnn
from lfqml.fusion import LogisticHead, MLPHead
from lfqml.metrics import classification_metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

ALPHAS = [0.0, 0.5, 0.75, 1.0]
SEEDS = list(range(10))
BUDGETS = [1, 2, 4, 8, 16]          # nb^2 = 16 terms total at 2 cuts (nb = 4 branches)


def term_summands(cd, observables, T):
    """The top-T truncated-sum summands per observable (the quantities Marshall's
    learned combination weighs): Re[c*_nu c_mu <A_nu|O_A|A_mu><B_nu|O_B|B_mu>]."""
    nb = len(cd.coeffs)
    mass = cutting._term_weights(cd).ravel()
    keep = np.argsort(mass)[::-1][:T]                     # top-T (nu,mu) indices
    C = np.outer(np.conj(cd.coeffs), cd.coeffs).ravel()
    feats = []
    for obs in observables:
        MA = np.zeros((nb, nb), dtype=complex)
        MB = np.zeros((nb, nb), dtype=complex)
        for nu in range(nb):
            for mu in range(nb):
                MA[nu, mu] = qsim.matrix_element(cd.A_branches[nu], cd.A_branches[mu],
                                                 obs.A_part, cd.n_A)
                MB[nu, mu] = qsim.matrix_element(cd.B_branches[nu], cd.B_branches[mu],
                                                 obs.B_part, cd.n_B)
        terms = (C * (MA * MB).ravel())[keep]
        feats.extend(list(np.real(terms)))
    return np.array(feats)


def qdial_point_at_budget(qcurve, T):
    """Q-dial point with the largest n_subexp <= T (matched budget), or None."""
    ok = [p for p in qcurve if p["n_subexp"] <= T]
    return max(ok, key=lambda p: p["n_subexp"]) if ok else None


def one_run(job):
    alpha, seed = job
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, trainable_coupling=True)
    X, y = datasets.synthetic_partition(alpha, 2, 2, 300, seed=seed)
    Xtr, ytr, Xte, yte = X[:180], y[:180], X[180:], y[180:]
    tq = train_qnn(cfg, Xtr, ytr, seed=seed, maxiter=60)
    pre_tr = [prepare(cfg, tq.params, x) for x in Xtr]
    pre_te = [prepare(cfg, tq.params, x) for x in Xte]
    cds_tr = [cutting.build_cut(pc) for pc in pre_tr]
    cds_te = [cutting.build_cut(pc) for pc in pre_te]

    # Q-dial reference curve on the SAME trained circuit
    from lfqml.models import evaluate_baselines
    res = evaluate_baselines(tq, Xtr, ytr, Xte, yte)
    qcurve = res["Qdial"]

    # raw fusion features: the strengthened Marshall+raw variant receives
    # the same extra inputs the Q-dial gets (reviewer fairness check)
    Rtr = np.array([cutting.subcircuit_raw_features(pc) for pc in pre_tr])
    Rte = np.array([cutting.subcircuit_raw_features(pc) for pc in pre_te])
    acc = lambda head, F: classification_metrics(yte, head.predict_proba(F))["accuracy"]

    rows = []
    for T in BUDGETS:
        Ftr = np.array([term_summands(cd, tq.observables, T) for cd in cds_tr])
        Fte = np.array([term_summands(cd, tq.observables, T) for cd in cds_te])
        accM = acc(LogisticHead().fit(Ftr, ytr), Fte)
        accMR = acc(LogisticHead().fit(np.hstack([Ftr, Rtr]), ytr), np.hstack([Fte, Rte]))
        # December 2026 control: the truncation gets the dial's head (MLP-8, the head class and
        # seed of models.evaluate_baselines), without and with the raw fusion features, so that
        # the two readouts differ only in WHICH reconstruction quantities they are given.
        accM_mlp = acc(MLPHead(hidden=8, seed=0).fit(Ftr, ytr), Fte)
        accMR_mlp = acc(MLPHead(hidden=8, seed=0).fit(np.hstack([Ftr, Rtr]), ytr), np.hstack([Fte, Rte]))
        pt = qdial_point_at_budget(qcurve, T)
        rows.append({"alpha": alpha, "seed": seed, "budget_T": T,
                     "acc_marshall": accM, "acc_marshall_raw": accMR,
                     "acc_marshall_mlp": accM_mlp, "acc_marshall_raw_mlp": accMR_mlp,
                     "acc_qdial": pt["accuracy"] if pt else None,
                     "qdial_n_subexp": pt["n_subexp"] if pt else None, "qdial_Q": pt["Q"] if pt else None,
                     "acc_fusion": res["B2_fusion_mlp"]["accuracy"],
                     "acc_B0": res["B0_uncut"]["accuracy"]})
    return rows


def run():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(a, s) for a in ALPHAS for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("LFQML_WORKERS", 6))) as ex:
        for rs in ex.map(one_run, jobs):
            rows.extend(rs)
            print(f"alpha={rs[0]['alpha']:.2f} seed={rs[0]['seed']}  " + "  ".join(
                f"T={r['budget_T']}:M={r['acc_marshall']:.2f}/Mmlp={r['acc_marshall_raw_mlp']:.2f}/Q={r['acc_qdial']:.2f}"
                for r in rs), flush=True)
    with open(os.path.join(RESULTS, "marshall_results.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print("\n=== means over seeds (per alpha, budget) ===")
    for a in ALPHAS:
        for T in BUDGETS:
            rs = [r for r in rows if r["alpha"] == a and r["budget_T"] == T]
            m = lambda k: np.mean([r[k] for r in rs])
            print(f"alpha={a:.2f} T={T:2d}: marshall={m('acc_marshall'):.3f} +raw={m('acc_marshall_raw'):.3f} "
                  f"mlp={m('acc_marshall_mlp'):.3f} mlp+raw={m('acc_marshall_raw_mlp'):.3f} "
                  f"qdial={m('acc_qdial'):.3f} fusion={m('acc_fusion'):.3f}")
    print("DONE -> results/marshall_results.json")


if __name__ == "__main__":
    run()
