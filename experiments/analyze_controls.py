"""
analyze_controls.py -- statistics for the December 2026 controls (no retraining).

Reads the result files of the control experiments and prints / stores every number the paper
quotes from them.  Sections (each is skipped if its result file is absent):

  sweep       exp_controls.py: uncoupled fusion against the coupled reference with the published
              budgets and with every model converged, against a matched-head reference, and with
              cross-register product features in the fusion head; trend of the gap in alpha
  original    the published sweep (independent_results.json) re-analysed: trend in alpha,
              stratified bootstrap, verdicts at margins 0.01 / 0.02 / 0.03, permutation p-values
  bench       exp_benchmarks_uncoupled.py: standard datasets with trained uncoupled fusion and
              the faithful Kawase sum
  dense       exp_dense_alpha.py: knee and frozen-fusion gap against cut entropy AND coupling angle;
              the near-product runs; product features on frozen fusion
  shots       exp_shots_sampled.py: sampled finite-shot comparison
  marshall    exp_marshall.py: learned truncation with the dial's head
  scale       exp_scaleup_exact.py: converged reference and fusion at 12-20 qubits
  dial        qdial_physical_results.json: medians and per-run ranges of the knee and its cost
  hardware    exp_hardware_shotnoise.py: device error against the ideal-sampler reference
  library     exp_qiskit_fixed.py: measured variance inflation at fixed shots
  gradients   exp_trainability_wide.py: gradient variance against width

Conventions: paired gap = model - reference per seed; percentile bootstrap, 10,000 resamples,
resampled within strata when the pairs come from several cells; equivalence at margin delta is
declared when the 90% bootstrap interval lies inside [-delta, +delta] (the bootstrap analogue
of two one-sided tests); p-values are two-sided sign-flip permutation tests of the mean paired
gap (exact enumeration for n <= 16 pairs, 100,000 random flips otherwise).

Outputs: results/controls_summary.json
Run:  python -m experiments.analyze_controls
"""
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr, rankdata

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "controls_summary.json")
MARGINS = (0.01, 0.02, 0.03)


def _load(name):
    path = os.path.join(RESULTS, name)
    return json.load(open(path)) if os.path.exists(path) else None


def signflip_p(d, rng=None, n_mc=100_000):
    """Two-sided sign-flip permutation p-value for the mean of paired differences d."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.mean())
    if len(d) <= 16:
        signs = np.array(list(itertools.product([1.0, -1.0], repeat=len(d))))
        return float(np.mean(np.abs(signs @ d) / len(d) >= obs - 1e-12))
    rng = rng or np.random.default_rng(0)
    signs = rng.choice([1.0, -1.0], size=(n_mc, len(d)))
    return float((np.sum(np.abs(signs @ d) / len(d) >= obs - 1e-12) + 1) / (n_mc + 1))


def paired(d, strata=None, n_boot=10_000, seed=0):
    """Mean paired gap, bootstrap CIs (stratified if strata given), permutation p, verdicts."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        boots = d[idx].mean(1)
    else:
        strata = np.asarray(strata)
        parts = []
        for s in np.unique(strata):
            ds = d[strata == s]
            parts.append(ds[rng.integers(0, len(ds), (n_boot, len(ds)))].sum(1))
        boots = np.sum(parts, axis=0) / len(d)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo90, hi90 = np.percentile(boots, [5, 95])
    out = {"n": int(len(d)), "gap": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
           "ci95": [float(lo), float(hi)], "ci90": [float(lo90), float(hi90)], "p_perm": signflip_p(d)}
    differs = bool(lo > 0 or hi < 0)
    for m in MARGINS:
        eq = bool(lo90 > -m and hi90 < m)
        out[f"verdict_{m}"] = ("equivalent*" if differs else "equivalent") if eq else \
            (("deficit" if d.mean() < 0 else "advantage") if differs else "inconclusive")
    return out


def paired_cluster(d, clusters, n_boot=10_000, seed=0):
    """As `paired`, but the bootstrap resamples whole clusters (seeds): used when one trained model
    enters several pairs, e.g. the same uncoupled-fusion model against the reference at each k."""
    d, clusters = np.asarray(d, float), np.asarray(clusters)
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    sums = np.array([d[clusters == c].sum() for c in ids]); cnts = np.array([(clusters == c).sum() for c in ids])
    idx = rng.integers(0, len(ids), (n_boot, len(ids)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5]); lo90, hi90 = np.percentile(boots, [5, 95])
    means = sums / cnts
    out = {"n": int(len(d)), "n_clusters": int(len(ids)), "gap": float(d.mean()), "ci95": [float(lo), float(hi)],
           "ci90": [float(lo90), float(hi90)], "p_perm": signflip_p(means)}
    differs = bool(lo > 0 or hi < 0)
    for m in MARGINS:
        eq = bool(lo90 > -m and hi90 < m)
        out[f"verdict_{m}"] = ("equivalent*" if differs else "equivalent") if eq else \
            (("deficit" if d.mean() < 0 else "advantage") if differs else "inconclusive")
    return out


def fmt(s):
    return (f"{s['gap']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] p={s['p_perm']:.3g} "
            f"({s['verdict_0.01']} / {s['verdict_0.02']} / {s['verdict_0.03']})")


def trend(alpha, d, seeds, n_boot=10_000):
    """OLS slope and intercept of the paired gap on alpha; seed-cluster bootstrap CI."""
    alpha, d, seeds = np.asarray(alpha, float), np.asarray(d, float), np.asarray(seeds)
    slope, icpt = np.polyfit(alpha, d, 1)
    rng = np.random.default_rng(0)
    useeds = np.unique(seeds)
    by = {s: np.where(seeds == s)[0] for s in useeds}
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([by[s] for s in rng.choice(useeds, len(useeds))])
        bs.append(np.polyfit(alpha[idx], d[idx], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rho, p = spearmanr(alpha, d)
    return {"slope_per_unit_alpha": float(slope), "slope_ci95": [float(lo), float(hi)], "intercept": float(icpt),
            "spearman_alpha_gap": float(rho), "spearman_p": float(p)}


def partial_spearman(x, y, controls):
    """Spearman partial correlation of x and y given the columns of `controls` (rank residuals)."""
    rx, ry = rankdata(x), rankdata(y)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in controls])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def boot_ci(fn, n, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    vals = [v for v in vals if np.isfinite(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def msd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


# --------------------------------------------------------------------------- #
def sec_sweep(S):
    for key, name, title in (("sweep", "controls_results.json", "ansatz A"),
                             ("sweep_ansatzB", "controls_ansatzB_results.json", "ansatz B, coupling fixed at pi/2")):
        d = _load(name)
        if d is not None:
            S[key] = _sweep(d["rows"], title)
    # does the fusion gap differ between the two circuit families?  Same seeds and data in both
    # files, so (gap under A) - (gap under B) is paired over seeds.
    dA, dB = _load("controls_results.json"), _load("controls_ansatzB_results.json")
    if dA is not None and dB is not None:
        out = {}
        for al in sorted({r["alpha"] for r in dA["rows"]}):
            g = []
            for d in (dA, dB):
                g.append({r["seed"]: r["acc_fus"] - r["acc_ref_lin"] for r in d["rows"]
                          if r["data"] == "large_test" and r["budget"] == "converged" and r["alpha"] == al})
            seeds = sorted(set(g[0]) & set(g[1]))
            out[str(al)] = paired([g[0][s_] - g[1][s_] for s_ in seeds])
        S["family_difference"] = out
        print("\n== fusion gap, ansatz A minus ansatz B (converged, 2000 test points; paired over seeds)")
        for al, b in out.items():
            print(f"   alpha={al}: {fmt(b)}")


def _sweep(rows, title):
    out = {}
    pairs = [("fus", "ref_lin"), ("fus", "ref_mlp"), ("fus_prod", "ref_lin"), ("fus_prod", "ref_mlp"), ("fus_prod", "fus"),
             ("ref_mlp", "ref_lin"), ("ref_q1", "ref_lin"), ("frozen", "ref_lin"), ("frozen_prod", "frozen")]
    print(f"\n== sweep controls (exp_controls.py), {title} ==")
    for data in ("paper", "large_test"):
        for budget in ("paper", "converged"):
            rs = [r for r in rows if r["data"] == data and r["budget"] == budget]
            alphas = sorted(set(r["alpha"] for r in rs))
            block = {"means": {}, "gaps": {}, "trend": {}, "optimiser": {}}
            print(f"\n-- data={data} ({rs[0]['n_test']} test points, {len(set(r['seed'] for r in rs))} seeds), budget={budget}")
            for key in ("ref_lin", "ref_mlp", "ref_q1", "fus", "fus_prod", "frozen", "frozen_prod"):
                block["means"][key] = {str(a): msd([r[f"acc_{key}"] for r in rs if r["alpha"] == a]) for a in alphas}
            print("   mean accuracy  " + "  ".join(f"a={a}" for a in alphas))
            for key, v in block["means"].items():
                print(f"   {key:12s} " + "  ".join(f"{v[str(a)]['mean']:.3f}" for a in alphas))
            for key in ("ref_lin", "ref_mlp", "fus", "fus_prod"):
                block["optimiser"][key] = {"nit_mean": float(np.mean([r[f"nit_{key}"] for r in rs])),
                                           "converged_frac": float(np.mean([r[f"converged_{key}"] for r in rs])),
                                           "train_acc": float(np.mean([r[f"train_acc_{key}"] for r in rs])),
                                           "grad_inf_median": float(np.median([r[f"grad_inf_{key}"] for r in rs]))}
            print("   optimiser: " + "; ".join(f"{k} nit {v['nit_mean']:.0f} conv {v['converged_frac']:.2f} train {v['train_acc']:.3f}"
                                               for k, v in block["optimiser"].items()))
            for a_key, b_key in pairs:
                name = f"{a_key}-{b_key}"
                g = {}
                for a in alphas:
                    sel = sorted([r for r in rs if r["alpha"] == a], key=lambda r: r["seed"])
                    g[str(a)] = paired([r[f"acc_{a_key}"] - r[f"acc_{b_key}"] for r in sel])
                sel = sorted(rs, key=lambda r: (r["alpha"], r["seed"]))
                dd = [r[f"acc_{a_key}"] - r[f"acc_{b_key}"] for r in sel]
                g["pooled"] = paired(dd, strata=[r["alpha"] for r in sel])
                block["gaps"][name] = g
                block["trend"][name] = trend([r["alpha"] for r in sel], dd, [r["seed"] for r in sel])
                print(f"   {name:20s} " + " | ".join(f"{g[str(a)]['gap']:+.3f} [{g[str(a)]['ci95'][0]:+.3f},{g[str(a)]['ci95'][1]:+.3f}] {g[str(a)]['verdict_0.02'][:6]}"
                                                    for a in alphas)
                      + f" | pooled {g['pooled']['gap']:+.3f} [{g['pooled']['ci95'][0]:+.3f},{g['pooled']['ci95'][1]:+.3f}] {g['pooled']['verdict_0.02']}"
                      + f" | slope {block['trend'][name]['slope_per_unit_alpha']:+.3f} [{block['trend'][name]['slope_ci95'][0]:+.3f},{block['trend'][name]['slope_ci95'][1]:+.3f}]")
            out[f"{data}/{budget}"] = block
    return out


def sec_original(S):
    ind = _load("independent_results.json")
    if ind is None:
        return
    print("\n== published sweep re-analysed (independent_results.json) ==")
    out = {"cells": {}}
    sel = sorted(ind, key=lambda r: (r["alpha"], r["seed"]))
    for a in sorted(set(r["alpha"] for r in ind)):
        rs = [r for r in sel if r["alpha"] == a]
        out["cells"][str(a)] = {"fusion-ref": paired([r["acc_indep"] - r["acc_B0"] for r in rs]),
                                "frozen-ref": paired([r["acc_frozen"] - r["acc_B0"] for r in rs])}
        print(f"   alpha={a}: uncoupled-ref {fmt(out['cells'][str(a)]['fusion-ref'])}")
    d = [r["acc_indep"] - r["acc_B0"] for r in sel]
    out["pooled_unstratified"] = paired(d)
    out["pooled_stratified"] = paired(d, strata=[r["alpha"] for r in sel])
    out["trend"] = trend([r["alpha"] for r in sel], d, [r["seed"] for r in sel])
    print(f"   pooled (stratified) {fmt(out['pooled_stratified'])}")
    print(f"   trend: gap = {out['trend']['intercept']:+.3f} {out['trend']['slope_per_unit_alpha']:+.3f} * alpha, slope CI "
          f"{out['trend']['slope_ci95']}, Spearman {out['trend']['spearman_alpha_gap']:+.3f} (p={out['trend']['spearman_p']:.3g})")
    S["original"] = out


def sec_bench(S):
    d = _load("bench_uncoupled_results.json")
    if d is None:
        return
    rows, out = d["rows"], {}
    print("\n== standard datasets, trained uncoupled fusion and faithful Kawase (exp_benchmarks_uncoupled.py) ==")
    for fam in ("A", "B"):
        for bud in ("paper", "converged"):
            print(f"-- ansatz {fam}, {bud} budgets")
            for ds in ("moons", "circles", "iris", "breast_cancer"):
                rs = sorted([r for r in rows if r["ansatz"] == fam and r["budget"] == bud and r["dataset"] == ds], key=lambda r: r["seed"])
                b = {"acc": {k: msd([r[f"acc_{k}"] for r in rs]) for k in ("ref_lin", "ref_mlp", "fus", "kawase", "frozen", "sum_frozen")},
                     "f1": {k: msd([r[f"f1_{k}"] for r in rs]) for k in ("ref_lin", "ref_mlp", "fus", "kawase", "frozen", "sum_frozen")},
                     "auc": {k: msd([r[f"auc_{k}"] for r in rs]) for k in ("ref_lin", "ref_mlp", "fus", "kawase", "frozen", "sum_frozen")},
                     "S_A": msd([r["S_A"] for r in rs]),
                     "gaps": {f"{x}-{y}": paired([r[f"acc_{x}"] - r[f"acc_{y}"] for r in rs])
                              for x, y in (("fus", "ref_lin"), ("fus", "ref_mlp"), ("fus", "kawase"), ("kawase", "ref_lin"),
                                           ("frozen", "ref_lin"), ("ref_mlp", "ref_lin"), ("fus", "frozen"))}}
                out[f"{fam}/{bud}/{ds}"] = b
                print(f"   {ds:14s} " + " ".join(f"{k} {v['mean']:.3f}±{v['sd']:.3f}" for k, v in b["acc"].items()))
                print(f"   {'':14s} S2-ref_lin {fmt(b['gaps']['fus-ref_lin'])}; S2-ref_mlp {fmt(b['gaps']['fus-ref_mlp'])}; "
                      f"S2-Kawase {fmt(b['gaps']['fus-kawase'])}")
    S["bench"] = out


def sec_dense(S):
    rows = _load("dense_alpha_results.json")
    if rows is None or "coupling_angle" not in rows[0]:
        print("\n== dense grid: rerun with coupling angle not available yet ==")
        return
    print("\n== dense grid (exp_dense_alpha.py rerun with the coupling angle) ==")
    a = lambda k: np.array([r[k] for r in rows], float)
    # knee: smallest Q within 0.02 of the Q=1 accuracy (the paper's definition, field kneeQ_abs);
    # the relative definition (95% of the Q=1 accuracy, field kneeQ) is reported as rho_knee95_SA
    S_A, knee, gap, alpha = a("cut_ent"), a("kneeQ_abs"), a("delta_mlp"), a("alpha")
    sinphi = np.abs(np.sin(a("coupling_angle")))
    kappa2 = (1 + 2 * sinphi) ** 2
    n = len(rows)
    out = {"n": n}

    def rho(x, y):
        r, p = spearmanr(x, y)
        return {"rho": float(r), "p": float(p), "ci95": boot_ci(lambda i: spearmanr(x[i], y[i])[0], n)}
    out["rho_knee_SA"], out["rho_knee_sinphi"] = rho(knee, S_A), rho(knee, sinphi)
    out["rho_gap_SA"], out["rho_gap_sinphi"] = rho(gap, S_A), rho(gap, sinphi)
    out["rho_SA_sinphi"], out["rho_knee_alpha"], out["rho_SA_alpha"] = rho(S_A, sinphi), rho(knee, alpha), rho(S_A, alpha)
    for name, x, y, ctrl in (("knee_SA|sinphi", knee, S_A, [sinphi]), ("knee_sinphi|SA", knee, sinphi, [S_A]),
                             ("knee_SA|alpha", knee, S_A, [alpha]), ("knee_SA|alpha,sinphi", knee, S_A, [alpha, sinphi]),
                             ("knee_sinphi|alpha", knee, sinphi, [alpha]),
                             ("gap_SA|sinphi", gap, S_A, [sinphi]), ("gap_sinphi|SA", gap, sinphi, [S_A]),
                             ("gap_SA|alpha", gap, S_A, [alpha])):
        out[f"partial_{name}"] = {"rho": partial_spearman(x, y, ctrl),
                                  "ci95": boot_ci(lambda i: partial_spearman(x[i], y[i], [c[i] for c in ctrl]), n)}
    out["knee_zero_runs"] = int(np.sum(knee == 0)); out["knee_values"] = sorted(set(knee.tolist()))
    out["rho_knee95_SA"], out["rho_knee95_sinphi"] = rho(a("kneeQ"), S_A), rho(a("kneeQ"), sinphi)
    near = (S_A < 0.05) & (alpha >= 0.5); strong = (S_A > 0.5) & (alpha >= 0.5)
    out["near_product"] = {"n": int(near.sum()), "S_A_mean": float(S_A[near].mean()), "acc_ref": float(a("acc_B0")[near].mean()),
                           "acc_frozen": float(a("acc_B2_mlp")[near].mean()), "acc_frozen_prod": float(a("acc_B2_mlp_prod")[near].mean()),
                           "abs_sin_phi_mean": float(sinphi[near].mean()), "n_strong": int(strong.sum()),
                           "acc_ref_strong": float(a("acc_B0")[strong].mean()), "acc_frozen_strong": float(a("acc_B2_mlp")[strong].mean())}
    # frozen-fusion gap by trained coupling angle: near pi the cross gate is close to a product of
    # local Z rotations (little entanglement) but removing it still changes the local states
    phi = np.mod(a("coupling_angle"), 2 * np.pi) / np.pi
    for name, sel in (("angle_near_pi", np.abs(phi - 1) < 0.1), ("angle_near_zero", np.minimum(phi, 2 - phi) < 0.1)):
        out[name] = {"n": int(sel.sum()), "frozen_gap_mean": float((a("acc_B0") - a("acc_B2_mlp"))[sel].mean()),
                     "S_A_mean": float(S_A[sel].mean())}
    out["frozen_prod-frozen"] = paired(a("acc_B2_mlp_prod") - a("acc_B2_mlp"), strata=alpha)
    out["frozen-ref"] = paired(a("acc_B2_mlp") - a("acc_B0"), strata=alpha)
    out["frozen_prod-ref"] = paired(a("acc_B2_mlp_prod") - a("acc_B0"), strata=alpha)
    out["kappa2_range"] = [float(kappa2.min()), float(kappa2.max())]
    for k in ("rho_knee_SA", "rho_knee_sinphi", "rho_SA_sinphi", "rho_gap_SA", "rho_gap_sinphi"):
        print(f"   {k:18s} {out[k]['rho']:+.3f} {out[k]['ci95']}")
    for k in [k for k in out if k.startswith("partial_")]:
        print(f"   {k:28s} {out[k]['rho']:+.3f} {out[k]['ci95']}")
    print(f"   knees equal to 0: {out['knee_zero_runs']}/{n}; near-product runs (S_A<0.05, alpha>=0.5): {out['near_product']}")
    print(f"   frozen+products - frozen: {fmt(out['frozen_prod-frozen'])}")
    S["dense"] = out


def sec_shots(S):
    d = _load("shots_sampled_results.json")
    if d is None:
        return
    rows, out = d["rows"], {"exact": {k: msd([m[f"exact_acc_{k}"] for m in d["models"]]) for k in ("recon", "S2", "S1")},
                            "kappa_k": msd([m["kappa_k"] for m in d["models"]])}
    print("\n== sampled finite-shot study (exp_shots_sampled.py) ==")
    for mode in ("per_circuit", "total"):
        for level in sorted(set(r["level"] for r in rows if r["mode"] == mode)):
            rs = sorted([r for r in rows if r["mode"] == mode and r["level"] == level], key=lambda r: r["seed"])
            b = {k: msd([r[k] for r in rs]) for k in rs[0] if k.startswith(("acc_", "feature_"))}
            b["S2-recon_exact"] = paired([r["acc_S2_exact"] - r["acc_recon_exact"] for r in rs])
            b["S2-recon_aware"] = paired([r["acc_S2_aware"] - r["acc_recon_aware"] for r in rs])
            b["recon_shots_total"], b["fusion_shots_total"] = rs[0]["recon_shots_total"], rs[0]["fusion_shots_total"]
            out[f"{mode}/{level}"] = b
            print(f"   {mode:11s} {level:7d}: recon {b['acc_recon_exact']['mean']:.3f}/{b['acc_recon_aware']['mean']:.3f}  "
                  f"S2 {b['acc_S2_exact']['mean']:.3f}/{b['acc_S2_aware']['mean']:.3f}  S2-recon (aware) {fmt(b['S2-recon_aware'])}")
    S["shots"] = out


def sec_marshall(S):
    rows = _load("marshall_results.json")
    if rows is None or "acc_marshall_mlp" not in rows[0]:
        return
    print("\n== learned truncation with the dial's head (exp_marshall.py) ==")
    out = {}
    for T in sorted(set(r["budget_T"] for r in rows)):
        rs = sorted([r for r in rows if r["budget_T"] == T], key=lambda r: (r["alpha"], r["seed"]))
        st = [r["alpha"] for r in rs]
        b = {"means": {k: float(np.mean([r[k] for r in rs])) for k in ("acc_qdial", "acc_marshall", "acc_marshall_raw", "acc_marshall_mlp",
                                                                      "acc_marshall_raw_mlp", "acc_fusion", "acc_B0")},
             "dial-logistic": paired([r["acc_qdial"] - r["acc_marshall"] for r in rs], strata=st),
             "dial-mlp": paired([r["acc_qdial"] - r["acc_marshall_mlp"] for r in rs], strata=st),
             "dial-mlp_raw": paired([r["acc_qdial"] - r["acc_marshall_raw_mlp"] for r in rs], strata=st),
             "dial_point_is_fusion_only": float(np.mean([r["qdial_Q"] == 0 for r in rs]))}
        out[str(T)] = b
        print(f"   T={T:2d}: dial {b['means']['acc_qdial']:.3f} trunc logistic {b['means']['acc_marshall']:.3f} / MLP {b['means']['acc_marshall_mlp']:.3f} "
              f"/ MLP+raw {b['means']['acc_marshall_raw_mlp']:.3f}; dial-MLP+raw {fmt(b['dial-mlp_raw'])}; Q=0 share {b['dial_point_is_fusion_only']:.2f}")
    S["marshall"] = out


def sec_scale(S):
    rows = _load("scaleup_exact_results.json")
    if rows is None:
        return
    print("\n== scale-up with exact gradients (exp_scaleup_exact.py) ==")
    out = {"reference": {}, "sample_size": {}}
    ref = [r for r in rows if r["block"] == "reference"]
    for n in sorted(set(r["qubits"] for r in ref)):
        for k in sorted(set(r["n_cuts"] for r in ref if r["qubits"] == n)):
            rs = sorted([r for r in ref if r["qubits"] == n and r["n_cuts"] == k], key=lambda r: r["seed"])
            keys = [x for x in ("ref_lin", "ref_mlp", "fus", "fus_prod", "mlp") if f"acc_{x}" in rs[0]]
            b = {"n_seeds": len(rs), "acc": {x: msd([r[f"acc_{x}"] for r in rs]) for x in keys},
                 "acc_big": {x: msd([r[f"acc_{x}_big"] for r in rs]) for x in keys},
                 "S_A": msd([r["S_A"] for r in rs]),
                 "nit": {x: float(np.mean([r[f"nit_{x}"] for r in rs])) for x in keys if f"nit_{x}" in rs[0]},
                 "converged": {x: float(np.mean([r[f"converged_{x}"] for r in rs])) for x in keys if f"converged_{x}" in rs[0]},
                 "minutes_ref": float(np.mean([r["seconds_ref_lin"] for r in rs]) / 60),
                 "minutes_fus": float(np.mean([r["seconds_fus"] for r in rs]) / 60),
                 "fus-ref_lin_big": paired([r["acc_fus_big"] - r["acc_ref_lin_big"] for r in rs]),
                 "fus_prod-ref_lin_big": paired([r["acc_fus_prod_big"] - r["acc_ref_lin_big"] for r in rs]),
                 "fus-ref_lin": paired([r["acc_fus"] - r["acc_ref_lin"] for r in rs]),
                 "mlp-fus_big": paired([r["acc_mlp_big"] - r["acc_fus_big"] for r in rs])}
            out["reference"][f"{n}/{k}"] = b
            print(f"   n={n:2d} k={k:2d} ({len(rs)} seeds): " + " ".join(f"{x} {b['acc'][x]['mean']:.3f}/{b['acc_big'][x]['mean']:.3f}" for x in keys)
                  + f" | fus-ref (2000 pts) {b['fus-ref_lin_big']['gap']:+.3f} {b['fus-ref_lin_big']['ci95']} | nit ref {b['nit']['ref_lin']:.0f} "
                  f"conv {b['converged']['ref_lin']:.2f} {b['minutes_ref']:.1f} min, fusion {b['minutes_fus']:.2f} min")
        rs = sorted([r for r in ref if r["qubits"] == n], key=lambda r: (r["n_cuts"], r["seed"]))
        if len(set(r["n_cuts"] for r in rs)) > 1:
            cl = [r["seed"] for r in rs]      # the fusion model of a seed is the same at every k
            out["reference"][f"{n}/pooled"] = {x: paired_cluster([r[a] - r[b] for r in rs], cl) for x, a, b in (
                ("fus-ref_lin_big", "acc_fus_big", "acc_ref_lin_big"), ("fus-ref_lin", "acc_fus", "acc_ref_lin"),
                ("fus_prod-ref_lin_big", "acc_fus_prod_big", "acc_ref_lin_big"), ("mlp-fus_big", "acc_mlp_big", "acc_fus_big"),
                ("ref_mlp-ref_lin_big", "acc_ref_mlp_big", "acc_ref_lin_big"))}
            print(f"   n={n:2d} pooled over k: fus-ref (2000 pts) {fmt(out['reference'][f'{n}/pooled']['fus-ref_lin_big'])}")
    ss = [r for r in rows if r["block"] == "sample_size"]
    for n in sorted(set(r["qubits"] for r in ss)):
        for ntr in sorted(set(r["n_train"] for r in ss if r["qubits"] == n)):
            rs = sorted([r for r in ss if r["qubits"] == n and r["n_train"] == ntr], key=lambda r: r["seed"])
            keys = [x for x in ("ref_lin", "fus", "fus_prod", "mlp") if all(f"acc_{x}" in r for r in rs)]
            b = {"n_seeds": len(rs), "acc": {x: msd([r[f"acc_{x}"] for r in rs]) for x in keys}}
            if "ref_lin" in keys:
                b["fus-ref_lin"] = paired([r["acc_fus"] - r["acc_ref_lin"] for r in rs])
            b["mlp-fus"] = paired([r["acc_mlp"] - r["acc_fus"] for r in rs])
            out["sample_size"][f"{n}/{ntr}"] = b
            print(f"   sample size n={n:2d} train={ntr:4d}: " + " ".join(f"{x} {b['acc'][x]['mean']:.3f}±{b['acc'][x]['sd']:.3f}" for x in keys))
    S["scale"] = out


def sec_dial(S):
    rows = _load("qdial_physical_results.json")
    if rows is None:
        return
    rows = rows["rows"] if isinstance(rows, dict) else rows
    print("\n== physical dial: medians and per-run ranges (qdial_physical_results.json) ==")
    out = {}
    for a in sorted(set(r["alpha"] for r in rows)):
        rs = [r for r in rows if r["alpha"] == a]
        knees = np.array([r["knee_physical_exact"] for r in rs], float)
        full = np.array([r["physical_exact"][-1]["retained_overhead_sq"] for r in rs], float)
        cost = np.array([[p["retained_overhead_sq"] for p in r["physical_exact"] if abs(p["Q"] - r["knee_physical_exact"]) < 1e-9][0] for r in rs], float)
        out[str(a)] = {"n": len(rs), "knee_mean": float(knees.mean()), "knee_median": float(np.median(knees)), "knees": knees.tolist(),
                       "full_overhead_mean": float(full.mean()), "full_overhead_runs": full.tolist(),
                       "knee_cost_mean": float(cost.mean()), "knee_cost_median": float(np.median(cost)), "knee_cost_runs": cost.tolist(),
                       "knee_cost_fraction_median": float(np.median(cost / full))}
        print(f"   alpha={a}: knee mean {knees.mean():.2f} median {np.median(knees):.2f} runs {knees.tolist()}; full overhead mean {full.mean():.1f} "
              f"(runs {full.min():.1f}-{full.max():.1f}); knee cost mean {cost.mean():.1f} median {np.median(cost):.1f}")
    S["dial"] = out


def sec_hardware(S):
    ref = _load("hardware_shotnoise_reference.json")
    if ref is None:
        return
    print("\n== equal-budget hardware runs against the ideal-sampler reference ==")
    out = {}
    dev = {"first": _load("hardware_budget_results.json"), "second": _load("hardware_qmi_budget.json")}
    for k in (1, 2, 3):
        b = {"ideal_recon": float(np.mean([r["err_recon_mean"] for r in ref if r["k"] == k])),
             "ideal_fusion": float(np.mean([r["err_fusion_mean"] for r in ref if r["k"] == k]))}
        for name, rows in dev.items():
            rs = [r for r in rows if r["k"] == k]
            b[f"{name}_recon"] = float(np.mean([r["err_recon"] for r in rs])); b[f"{name}_fusion"] = float(np.mean([r["err_fusion"] for r in rs]))
            b[f"{name}_n"] = len(rs)
        allr = [r for rows in dev.values() for r in rows if r["k"] == k]
        b["all_recon"], b["all_fusion"], b["all_n"] = float(np.mean([r["err_recon"] for r in allr])), float(np.mean([r["err_fusion"] for r in allr])), len(allr)
        b["all_ratio_of_means"] = b["all_recon"] / b["all_fusion"]; b["all_mean_ratio"] = float(np.mean([r["err_recon"] / r["err_fusion"] for r in allr]))
        out[str(k)] = b
        print(f"   k={k}: ideal sampler recon {b['ideal_recon']:.3f} fusion {b['ideal_fusion']:.4f} | devices ({b['all_n']} runs) recon {b['all_recon']:.3f} "
              f"fusion {b['all_fusion']:.3f} | ratio of means {b['all_ratio_of_means']:.1f}, mean ratio {b['all_mean_ratio']:.1f}")
    S["hardware"] = out


def sec_library(S):
    rows = _load("qiskit_fixed_results.json")
    if rows is None:
        return
    print("\n== library check at fixed shots (exp_qiskit_fixed.py) ==")
    out = {}
    for k in sorted(set(r["n_cuts"] for r in rows)):
        rs = [r for r in rows if r["n_cuts"] == k]
        per_obs = np.concatenate([r["overhead_measured"] for r in rs])
        out[str(k)] = {"n_seeds": len(rs), "n_circuits": rs[0]["n_circuits"], "total_shots": rs[0]["total_shots"],
                       "reported": rs[0]["overhead_reported"], "measured_mean": float(per_obs.mean()),
                       "measured_over_9k": float(per_obs.mean() / 9 ** k), "measured_over_9k_range": [float(per_obs.min() / 9 ** k), float(per_obs.max() / 9 ** k)],
                       "mean_abs_error": float(np.mean([r["mean_abs_error"] for r in rs])),
                       "max_abs_error": float(np.mean([r["max_abs_error_mean"] for r in rs]))}
        print(f"   k={k}: {out[str(k)]}")
    ks = np.array(sorted(int(k) for k in out)); m = np.array([out[str(k)]["measured_mean"] for k in ks])
    out["fit_base"] = float(np.exp(np.polyfit(ks, np.log(m), 1)[0]))
    print(f"   fitted growth of the measured variance inflation: {out['fit_base']:.2f}^k")
    S["library"] = out


def sec_noise(S):
    """Simulated device noise with matched controls (exp_noise_matched.py)."""
    rows = _load("noise_matched_results.json")
    if rows is None:
        return
    keys = ["err_recon_noisy", "err_recon_ideal", "err_uncut_noisy", "err_fusion_noisy", "err_fusion_20k", "err_fusion_estimator"]
    out = {}
    print("\n== simulated device noise, matched controls: mean |error| of <Z_0> over 5 instances")
    print("   " + " | ".join(k_.replace("err_", "") for k_ in keys))
    for m in sorted({r["noise"] for r in rows}):
        for k in sorted({r["n_cuts"] for r in rows}):
            rs = sorted([r for r in rows if r["noise"] == m and r["n_cuts"] == k], key=lambda r: r["seed"])
            if not rs:
                continue
            b = {k_: msd([r[k_] for r in rs]) for k_ in keys}
            b["recon_noisy-uncut_noisy"] = paired([r["err_recon_noisy"] - r["err_uncut_noisy"] for r in rs])
            b["recon_noisy-fusion_noisy"] = paired([r["err_recon_noisy"] - r["err_fusion_noisy"] for r in rs])
            out[f"{m}/{k}"] = b
            print(f"   {m:13s} k={k}: " + " | ".join(f"{b[k_]['mean']:.4f}" for k_ in keys)
                  + f"   recon-uncut {fmt(b['recon_noisy-uncut_noisy'])}   recon-fusion {fmt(b['recon_noisy-fusion_noisy'])}")
        rs = [r for r in rows if r["noise"] == m]
        out[f"{m}/all"] = {k_: msd([r[k_] for r in rs]) for k_ in keys}
        out[f"{m}/all"]["recon_noisy-uncut_noisy"] = paired([r["err_recon_noisy"] - r["err_uncut_noisy"] for r in rs], strata=[r["n_cuts"] for r in rs])
        out[f"{m}/all"]["recon_noisy-fusion_noisy"] = paired([r["err_recon_noisy"] - r["err_fusion_noisy"] for r in rs], strata=[r["n_cuts"] for r in rs])
        print(f"   {m:13s} all: " + " | ".join(f"{out[f'{m}/all'][k_]['mean']:.4f}" for k_ in keys)
              + f"   recon-uncut {fmt(out[f'{m}/all']['recon_noisy-uncut_noisy'])}   recon-fusion {fmt(out[f'{m}/all']['recon_noisy-fusion_noisy'])}")
    S["noise"] = out


def sec_gradients(S):
    rows = _load("trainability_wide_results.json")
    if rows is None:
        return
    print("\n== gradient variance against width (exp_trainability_wide.py) ==")
    out = {}
    d = sorted([r for r in rows if r["kind"] == "deep_probe"], key=lambda r: r["qubits"])
    ns, vs = np.array([r["qubits"] for r in d]), np.array([r["grad_var"] for r in d])
    out["deep_probe"] = {"qubits": ns.tolist(), "grad_var": vs.tolist(),
                         "slopes": {f"{lo}-{hi}": float(np.polyfit(ns[(ns >= lo) & (ns <= hi)], np.log(vs[(ns >= lo) & (ns <= hi)]), 1)[0])
                                    for lo, hi in ((2, 10), (2, 16), (8, 16), (10, 16))}}
    print("   deep probe:", {int(n): float(f"{v:.3g}") for n, v in zip(ns, vs)}, out["deep_probe"]["slopes"])
    for kind in ("paper_coupled", "paper_half"):
        rs = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["qubits"])
        out[kind] = {"qubits": [r["qubits"] for r in rs], "pre": [r["grad_var_pre_A_mean"] for r in rs], "post": [r["grad_var_post_A_mean"] for r in rs],
                     "first": [r["grad_var_first_layer_q0"] for r in rs]}
        q = np.array(out[kind]["qubits"], float)
        out[kind]["slope_post"] = float(np.polyfit(q, np.log(out[kind]["post"]), 1)[0])
        out[kind]["slope_pre"] = float(np.polyfit(q, np.log(out[kind]["pre"]), 1)[0])
        print(f"   {kind}: post-block variance {[float(f'{v:.3g}') for v in out[kind]['post']]} (slope {out[kind]['slope_post']:+.3f}/qubit); "
              f"pre-block {[float(f'{v:.3g}') for v in out[kind]['pre']]} (slope {out[kind]['slope_pre']:+.3f}/qubit)")
    S["gradients"] = out


def run():
    S = {}
    for sec in (sec_sweep, sec_original, sec_bench, sec_dense, sec_shots, sec_marshall, sec_scale, sec_dial, sec_hardware, sec_library,
                sec_noise, sec_gradients):
        sec(S)
    with open(OUT, "w") as f:
        json.dump(S, f, indent=1)
    print("\nDONE ->", OUT)


if __name__ == "__main__":
    run()
