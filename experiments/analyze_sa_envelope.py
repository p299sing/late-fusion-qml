"""
analyze_sa_envelope.py -- does the cut entanglement S_A bound the gap of late fusion?

The submitted appendix conjectured an envelope for the accuracy gap of fusion,

    gap  <=  C * (1 - 2^(-S_A))            (C a task-dependent constant),

and reported that it "holds for 93% of runs at C ~ 10" on the 104-run dense grid.  This script
checks that statement in four parts and writes results/sa_envelope_check.json.

  1  dense grid      the 104 runs the envelope was fitted on (results/dense_alpha_results.json,
                     frozen-fusion gap on 70 test points): the reported statistics, which runs
                     violate the envelope, and for how many runs the right-hand side says anything
                     (an accuracy gap cannot exceed 1).
  2  controls        the 200 converged runs with 2000 test points (results/controls_results.json):
                     the gap of frozen fusion and of uncoupled fusion against S_A.
  3  counterexample  coupled circuits whose coupling angle is FIXED at pi.  R_ZZ(pi) = -i Z(x)Z is a
                     product of local unitaries, so S_A = 0 for every input, exactly; deleting the
                     gates (frozen fusion) still changes the local states.  Any envelope that
                     vanishes at S_A = 0 predicts a zero gap here.
  4  what S_A does   for a pure state, I(A:B) = 2 S_A, and the correlation bound of Wolf, Verstraete,
     bound           Hastings and Cirac (PRL 100, 070502) gives, for ||O_A||, ||O_B|| <= 1,
                         |<O_A O_B> - <O_A><O_B>|  <=  2 sqrt(ln 2 * S_A)        (S_A in bits).
                     Checked on random pure states and, input by input, on trained coupled circuits.

Run:  OMP_NUM_THREADS=1 python -m experiments.analyze_sa_envelope
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json

import numpy as np
from scipy.stats import spearmanr

from lfqml import datasets, fastgrad as fg, qsim
from lfqml.circuits import QNNConfig
from lfqml.fusion import MLPHead
from lfqml.metrics import classification_metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "sa_envelope_check.json")
ALPHAS, SEEDS_CX, HIDDEN = [0.25, 0.5, 0.75, 1.0], list(range(20)), 8


def g(S):
    return 1.0 - 2.0 ** (-np.asarray(S, dtype=float))


def envelope_stats(S, gap, constants=(1, 2, 5, 10, 20, 50, 100)):
    S, gap = np.asarray(S, float), np.asarray(gap, float)
    rhs1 = g(S)
    slope, icpt = np.polyfit(rhs1, gap, 1)
    resid = gap - (slope * rhs1 + icpt)
    out = {"n": int(len(S)), "spearman_S_gap": float(spearmanr(S, gap)[0]), "spearman_p": float(spearmanr(S, gap)[1]),
           "linear_fit_R2": float(1 - (resid ** 2).sum() / ((gap - gap.mean()) ** 2).sum()),
           "max_gap": float(gap.max()), "constant_needed_for_all_runs": float(np.max(gap[gap > 0] / rhs1[gap > 0])),
           "by_constant": {}}
    for C in constants:
        holds, informative = gap <= C * rhs1, C * rhs1 < gap.max()     # informative: RHS below the largest observed gap
        viol = ~holds
        out["by_constant"][str(C)] = {
            "holds_fraction": float(holds.mean()), "violations": int(viol.sum()),
            "rhs_above_1_fraction": float((C * rhs1 > 1).mean()),
            "informative_runs": int(informative.sum()),
            "holds_among_informative": int((holds & informative).sum()),
            "largest_S_among_violations": float(S[viol].max()) if viol.any() else None,
            "runs_with_S_up_to_that_value": int((S <= S[viol].max()).sum()) if viol.any() else None}
    out["mean_gap_by_S_bin"] = {f"[{lo},{hi})": {"n": int(m.sum()), "mean_gap": float(gap[m].mean()), "max_gap": float(gap[m].max())}
                                for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.01))
                                for m in [(S >= lo) & (S < hi)] if m.any()}
    return out


def part_dense():
    d = json.load(open(os.path.join(RESULTS, "dense_alpha_results.json")))
    return envelope_stats([r["cut_ent"] for r in d], [r["delta_mlp"] for r in d])


def part_controls():
    rows = [r for r in json.load(open(os.path.join(RESULTS, "controls_results.json")))["rows"]
            if r["data"] == "large_test" and r["budget"] == "converged"]
    S = [r["S_A"] for r in rows]
    return {"frozen_vs_ref_lin": envelope_stats(S, [r["acc_ref_lin"] - r["acc_frozen"] for r in rows]),
            "uncoupled_vs_ref_lin": envelope_stats(S, [r["acc_ref_lin"] - r["acc_fus"] for r in rows]),
            "uncoupled_vs_ref_mlp": envelope_stats(S, [r["acc_ref_mlp"] - r["acc_fus"] for r in rows])}


def _acc(y, p):
    return float(classification_metrics(y, p)["accuracy"])


def part_counterexample():
    """Coupled circuit with the coupling fixed at pi: S_A = 0 exactly, frozen fusion still loses."""
    rzz_pi = np.diag(np.exp(-0.5j * np.pi * np.array([1, -1, -1, 1])))
    local = -1j * np.kron(qsim.Z, qsim.Z)
    controls = {(r["alpha"], r["seed"]): r for r in json.load(open(os.path.join(RESULTS, "controls_results.json")))["rows"]
                if r["data"] == "large_test" and r["budget"] == "converged"}
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, ansatz="A", trainable_coupling=False, coupling_init=np.pi)
    rows = []
    for alpha in ALPHAS:
        for seed in SEEDS_CX:
            X, y = datasets.synthetic_partition(alpha, 2, 2, n_samples=2150, seed=seed)
            Xtr, ytr, Xte, yte = X[:150], y[:150], X[150:], y[150:]
            ref = fg.train_coupled(cfg, Xtr, ytr, seed=seed, head="linear", maxiter=5000)
            circ = fg.CoupledCircuit(cfg, Xte)
            S = circ.cut_entropy(ref.params)
            F = circ.features(ref.params)                                   # <Z_q> (4), <Z_a Z_b> (2)
            pairs = [(a, b) for (a, b) in cfg.cross_pairs]
            conn = max(float(np.max(np.abs(F[:, 4 + j] - F[:, a] * F[:, b]))) for j, (a, b) in enumerate(pairs))
            frozen = fg.FastModel(kind="fusion-mlp", cfg=fg.ProductCircuit(cfg, Xtr[:1]).cfg, params=ref.params,
                                  head=None, hidden=HIDDEN, products=False, history={})
            head = MLPHead(hidden=HIDDEN, seed=seed).fit(frozen.features(Xtr), ytr)
            # the same head trained on the local features of the COUPLED state (its own marginals)
            Ftr = fg.CoupledCircuit(cfg, Xtr).features(ref.params)
            head_loc = MLPHead(hidden=HIDDEN, seed=seed).fit(Ftr[:, :4], ytr)
            rows.append({"alpha": alpha, "seed": seed, "max_S_A": float(S.max()), "max_connected_correlator": conn,
                         "converged_ref": ref.history["converged"],
                         "acc_ref": _acc(yte, ref.predict_proba(Xte)),
                         "acc_frozen": _acc(yte, head.predict_proba(frozen.features(Xte))),
                         "acc_local_of_coupled": _acc(yte, head_loc.predict_proba(F[:, :4])),
                         "acc_uncoupled_fusion": controls[(alpha, seed)]["acc_fus"]})
    gap = np.array([r["acc_ref"] - r["acc_frozen"] for r in rows])
    gloc = np.array([r["acc_ref"] - r["acc_local_of_coupled"] for r in rows])
    gunc = np.array([r["acc_ref"] - r["acc_uncoupled_fusion"] for r in rows])
    summary = {"rzz_pi_equals_minus_i_ZZ": bool(np.allclose(rzz_pi, local)), "n_runs": len(rows),
               "max_S_A_over_all_inputs": float(max(r["max_S_A"] for r in rows)),
               "max_connected_correlator": float(max(r["max_connected_correlator"] for r in rows)),
               "all_references_converged": bool(all(r["converged_ref"] for r in rows)),
               "frozen_gap_mean": float(gap.mean()), "frozen_gap_max": float(gap.max()),
               "frozen_gap_above_0.05": int((gap > 0.05).sum()),
               "local_of_coupled_gap_mean": float(gloc.mean()), "local_of_coupled_gap_max": float(gloc.max()),
               "uncoupled_gap_mean": float(gunc.mean()),
               "by_alpha": {str(a): {"acc_ref": float(np.mean([r["acc_ref"] for r in rows if r["alpha"] == a])),
                                     "acc_frozen": float(np.mean([r["acc_frozen"] for r in rows if r["alpha"] == a])),
                                     "acc_local_of_coupled": float(np.mean([r["acc_local_of_coupled"] for r in rows if r["alpha"] == a])),
                                     "acc_uncoupled_fusion": float(np.mean([r["acc_uncoupled_fusion"] for r in rows if r["alpha"] == a]))}
                            for a in ALPHAS}}
    return {"summary": summary, "rows": rows}


def _random_unitary(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def part_correlation_bound(n_states=20000, seed=0):
    """|<O_A O_B> - <O_A><O_B>| <= 2 sqrt(ln2 * S_A) for pure states, O = +-1-valued local observables."""
    rng = np.random.default_rng(seed)
    worst, tight = 0.0, []
    for i in range(n_states):
        dA = dB = 2 if i % 2 == 0 else 4
        # Schmidt spectra from nearly product to maximally entangled
        lam = rng.dirichlet(np.full(dA, 10.0 ** rng.uniform(-3, 1)))
        psi = _random_unitary(dA, rng) @ np.diag(np.sqrt(lam)) @ _random_unitary(dB, rng).T        # (dA, dB) amplitudes
        # entropy from the Schmidt weights themselves: an SVD of psi rounds weights below 1e-15 to zero
        S = float(-np.sum([p * np.log2(p) for p in lam if p > 0]))
        sgnA, sgnB = rng.choice([-1.0, 1.0], dA), rng.choice([-1.0, 1.0], dB)
        UA, UB = _random_unitary(dA, rng), _random_unitary(dB, rng)
        OA, OB = UA @ np.diag(sgnA) @ UA.conj().T, UB @ np.diag(sgnB) @ UB.conj().T
        rhoA, rhoB = psi @ psi.conj().T, psi.T @ psi.conj()
        joint = float(np.real(np.einsum("ab,ac,bd,cd->", psi.conj(), OA, OB, psi)))
        conn = abs(joint - float(np.real(np.trace(rhoA @ OA))) * float(np.real(np.trace(rhoB @ OB))))
        bound = 2.0 * np.sqrt(np.log(2.0) * S)
        if S > 1e-9:
            worst = max(worst, conn / bound)                # (the ratio is reported for states that are not product states)
        tight.append(conn - bound)
    # trained coupled circuits of the paper's family, input by input
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, ansatz="A", trainable_coupling=True)
    worst_c, n_inputs, n_viol = 0.0, 0, 0
    for alpha in ALPHAS:
        for s in range(5):
            X, y = datasets.synthetic_partition(alpha, 2, 2, n_samples=2150, seed=s)
            ref = fg.train_coupled(cfg, X[:150], y[:150], seed=s, head="linear", maxiter=5000)
            circ = fg.CoupledCircuit(cfg, X[150:])
            S, F = circ.cut_entropy(ref.params), circ.features(ref.params)
            for j, (a, b) in enumerate(cfg.cross_pairs):
                conn = np.abs(F[:, 4 + j] - F[:, a] * F[:, b])
                bound = 2.0 * np.sqrt(np.log(2.0) * np.maximum(S, 0.0))
                n_viol += int(np.sum(conn > bound + 1e-9))
                ok = S > 1e-9
                worst_c = max(worst_c, float(np.max(conn[ok] / bound[ok])))
                n_inputs += len(S)
    return {"random_states": {"n": n_states, "violations": int(np.sum(np.array(tight) > 1e-9)),
                              "largest_ratio_lhs_over_bound": float(worst)},
            "trained_coupled_circuits": {"runs": 20, "inputs_times_pairs": n_inputs, "violations": n_viol,
                                         "largest_ratio_lhs_over_bound": float(worst_c)}}


def main():
    out = {"dense_grid_frozen_gap": part_dense(), "controls_converged_2000_test_points": part_controls(),
           "counterexample_coupling_fixed_at_pi": part_counterexample(),
           "correlation_bound": part_correlation_bound()}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    d = out["dense_grid_frozen_gap"]
    c10 = d["by_constant"]["10"]
    print(f"dense grid (104 runs): Spearman {d['spearman_S_gap']:.2f}, R2 {d['linear_fit_R2']:.2f}; at C=10 the envelope holds for "
          f"{c10['holds_fraction'] * 100:.0f}% of runs; the {c10['violations']} violations all have S_A <= "
          f"{c10['largest_S_among_violations']:.3f} bits ({c10['runs_with_S_up_to_that_value']} runs lie in that range); "
          f"the right-hand side is below the largest observed gap for {c10['informative_runs']} runs, of which "
          f"{c10['holds_among_informative']} satisfy it; C needed for all runs: {d['constant_needed_for_all_runs']:.0f}")
    for k, v in out["controls_converged_2000_test_points"].items():
        print(f"controls {k}: Spearman {v['spearman_S_gap']:+.2f} (p={v['spearman_p']:.2g}), R2 {v['linear_fit_R2']:.2f}, "
              f"C=10 violations {v['by_constant']['10']['violations']}, bins {json.dumps({b: round(x['mean_gap'], 3) for b, x in v['mean_gap_by_S_bin'].items()})}")
    s = out["counterexample_coupling_fixed_at_pi"]["summary"]
    print(f"coupling fixed at pi ({s['n_runs']} runs): R_ZZ(pi) = -i Z(x)Z: {s['rzz_pi_equals_minus_i_ZZ']}; max S_A {s['max_S_A_over_all_inputs']:.1e}; "
          f"max connected correlator {s['max_connected_correlator']:.1e}; frozen-fusion gap mean {s['frozen_gap_mean']:.3f}, max {s['frozen_gap_max']:.3f}, "
          f"above 0.05 in {s['frozen_gap_above_0.05']} runs; local features of the coupled state: gap mean {s['local_of_coupled_gap_mean']:+.3f}; "
          f"uncoupled fusion: gap mean {s['uncoupled_gap_mean']:+.3f}")
    print("   by alpha:", json.dumps({a: {k: round(x, 3) for k, x in v.items()} for a, v in s["by_alpha"].items()}))
    b = out["correlation_bound"]
    print(f"correlation bound: random states {b['random_states']['violations']} violations in {b['random_states']['n']}, largest lhs/bound "
          f"{b['random_states']['largest_ratio_lhs_over_bound']:.3f}; trained circuits {b['trained_coupled_circuits']['violations']} violations in "
          f"{b['trained_coupled_circuits']['inputs_times_pairs']}, largest lhs/bound {b['trained_coupled_circuits']['largest_ratio_lhs_over_bound']:.3f}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
