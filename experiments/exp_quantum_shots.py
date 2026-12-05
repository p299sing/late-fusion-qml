"""
exp_quantum_shots.py -- the entangled-data boundary at several shot budgets.

exp_quantum.py estimates every feature from 400 shots.  For theta < pi/4 the label of
datasets.quantum_correlation_states is still present in one local marginal, <Z_b> = +/- cos(2 theta)
(before the per-sample local rotation noise), so with exact features fusion is lossless at every
theta except theta = pi/4.  Where the measured fusion curve falls is therefore set by the ratio of
that marginal to the shot noise 1/sqrt(shots), i.e. by the shot budget.  This script repeats the
experiment for several budgets (and for exact features) so that the shift with shots is the result
and only the endpoint theta = pi/4 carries the "fusion must fail" statement.

Same data, split, heads and random streams as exp_quantum.py; the 400-shot rows reproduce
results/quantum_results.json exactly (asserted below when that file is present).

Outputs: results/quantum_shots_results.json
Run:  python -m experiments.exp_quantum_shots
"""
import json
import os
from multiprocessing import Pool

import numpy as np

from lfqml import datasets
from lfqml.fusion import MLPHead
from lfqml.metrics import classification_metrics
from experiments.exp_quantum import THETAS, SEEDS, N, NOISE, local_features, joint_features, data_entanglement

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "quantum_shots_results.json")
SHOTS = [25, 100, 400, 1600, 6400, 25600, None]          # None = exact expectation values


def one(job):
    theta, seed, shots = job
    states, y = datasets.quantum_correlation_states(theta, n_samples=N, noise=NOISE, seed=seed)
    ntr = int(0.7 * N)
    rng = np.random.default_rng(1000 + seed)
    Ffus = local_features(states, shots=shots, rng=rng)
    Fjnt = joint_features(states, shots=shots, rng=rng)
    fus = MLPHead(hidden=12, seed=seed).fit(Ffus[:ntr], y[:ntr])
    jnt = MLPHead(hidden=12, seed=seed).fit(Fjnt[:ntr], y[:ntr])
    acc_fus = classification_metrics(y[ntr:], fus.predict_proba(Ffus[ntr:]))["accuracy"]
    acc_jnt = classification_metrics(y[ntr:], jnt.predict_proba(Fjnt[ntr:]))["accuracy"]
    # the local signal: |<Z_b>| averaged over the data (cos(2 theta) reduced by the local rotation noise)
    zb = np.array([abs(np.real(np.vdot(s, np.kron(np.eye(2), np.diag([1.0, -1.0])) @ s))) for s in states])
    return {"theta": float(theta), "seed": seed, "shots": shots, "data_entanglement": data_entanglement(states),
            "mean_abs_Zb": float(zb.mean()), "cos_2theta": float(abs(np.cos(2 * theta))),
            "snr": (float(zb.mean() * np.sqrt(shots)) if shots else None),
            "acc_fusion": float(acc_fus), "acc_joint": float(acc_jnt)}


def run():
    jobs = [(t, s, sh) for sh in SHOTS for t in THETAS for s in SEEDS]
    with Pool(8) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    ref_path = os.path.join(RESULTS, "quantum_results.json")
    if os.path.exists(ref_path):                           # the 400-shot rows are the published experiment
        ref = {(round(r["theta"], 6), r["seed"]): r for r in json.load(open(ref_path))}
        for r in rows:
            if r["shots"] == 400:
                o = ref[(round(r["theta"], 6), r["seed"])]
                assert abs(o["acc_fusion"] - r["acc_fusion"]) < 1e-12 and abs(o["acc_joint"] - r["acc_joint"]) < 1e-12
        print("400-shot rows reproduce results/quantum_results.json exactly")
    with open(OUT, "w") as f:
        json.dump({"protocol": {"thetas": [float(t) for t in THETAS], "seeds": SEEDS, "n": N, "local_noise": NOISE,
                                "shots": SHOTS, "head": "MLPHead(hidden=12)"}, "rows": rows}, f, indent=1)
    print(f"{'shots':>7} | " + " ".join(f"S={np.mean([r['data_entanglement'] for r in rows if r['theta'] == float(t)]):.2f}" for t in THETAS))
    for sh in SHOTS:
        rs = [r for r in rows if r["shots"] == sh]
        line = " ".join(f"{np.mean([r['acc_fusion'] for r in rs if r['theta'] == float(t)]):6.3f}" for t in THETAS)
        jl = min(np.mean([r['acc_joint'] for r in rs if r['theta'] == float(t)]) for t in THETAS)
        print(f"{str(sh):>7} | {line}   (joint >= {jl:.3f})")
    print("DONE ->", OUT)


if __name__ == "__main__":
    run()
