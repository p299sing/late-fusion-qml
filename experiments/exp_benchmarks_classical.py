"""
exp_benchmarks_classical.py -- classical anchors on the four standard datasets, same splits.

exp_benchmarks_uncoupled.py trains the quantum models (coupled reference, uncoupled fusion,
Kawase sum) on moons / circles / iris / breast-cancer with a 70/30 split per seed.  This script
trains two tuned classical models on the IDENTICAL train split and scores them on the identical
test split (seeds 0-9), so that the statement "classical models match or exceed the quantum
models" can be checked dataset by dataset:

  svm   SVM-RBF, C in {0.5, 1, 5, 10} and gamma in {scale, 0.5, 1, 2} chosen by 5-fold
        cross-validation on the train split
  mlp   MLP (32, 16), 2000 iterations

Each model is fitted twice: on the features that the quantum models receive (PCA and angle
scaling fitted on the train split; "same" features) and, where the two differ (breast-cancer,
PCA-4 of 30 features), on the standardised raw features ("raw").

Outputs: results/bench_classical_results.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_benchmarks_classical
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.exp_benchmarks_uncoupled import SEEDS, SPECS, split

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "bench_classical_results.json")
GRID = {"C": [0.5, 1, 5, 10], "gamma": ["scale", 0.5, 1, 2]}


def _fit_score(Xtr, ytr, Xte, yte, seed):
    svm = GridSearchCV(SVC(kernel="rbf"), GRID, cv=5).fit(Xtr, ytr)
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=seed).fit(Xtr, ytr)
    return float(svm.score(Xte, yte)), float(mlp.score(Xte, yte))


def main():
    rows = []
    for i, (name, load, n_pca, _) in enumerate(SPECS):
        for seed in SEEDS:
            Xtr, ytr, Xte, yte = split(i, seed)                 # the features of the quantum models
            row = {"dataset": name, "seed": seed, "n_train": int(len(ytr)), "n_test": int(len(yte))}
            row["acc_svm_same"], row["acc_mlp_same"] = _fit_score(Xtr, ytr, Xte, yte, seed)
            if n_pca is not None:                               # raw features, same split
                X, y = load(seed)
                idx = np.random.default_rng(seed).permutation(len(X))
                ntr = int(0.7 * len(X))
                tr, te = idx[:ntr], idx[ntr:]
                assert np.array_equal(y[tr], ytr) and np.array_equal(y[te], yte)
                sc = StandardScaler().fit(X[tr])
                row["acc_svm_raw"], row["acc_mlp_raw"] = _fit_score(sc.transform(X[tr]), ytr, sc.transform(X[te]), yte, seed)
            rows.append(row)
    protocol = {"seeds": SEEDS, "split": "identical to exp_benchmarks_uncoupled.split", "svm_grid": GRID,
                "svm_selection": "5-fold cross-validation on the train split", "mlp": "(32, 16), max_iter 2000"}
    with open(OUT, "w") as f:
        json.dump({"protocol": protocol, "rows": rows}, f, indent=1)
    print(f"{'dataset':14s} {'svm':>7} {'mlp':>7} {'svm raw':>8} {'mlp raw':>8}   (mean test accuracy, {len(SEEDS)} seeds)")
    for name, _, _, _ in SPECS:
        rs = [r for r in rows if r["dataset"] == name]
        m = lambda k: f"{np.mean([r[k] for r in rs]):.3f}" if k in rs[0] else "   -  "
        print(f"{name:14s} {m('acc_svm_same'):>7} {m('acc_mlp_same'):>7} {m('acc_svm_raw'):>8} {m('acc_mlp_raw'):>8}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
