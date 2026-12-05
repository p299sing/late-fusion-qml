"""
exp_hardware_shotnoise.py -- the shot-noise-only reference for the equal-budget hardware runs.

exp_hardware_budget.py / exp_hardware_qmi.py split 8000 shots evenly over each readout's
circuits on IBM devices: 12 / 72 / 432 subexperiments at 666 / 111 / 18 shots for k = 1, 2, 3 cuts,
and 2 subcircuits at 4000 shots for fusion.  To separate what the DEVICE adds from what the
shot split alone costs, this script replays the same three circuit instances per k (same seed
and generator) on an ideal sampler: shots are drawn from the exact outcome distribution of every
circuit, 2000 times, and the same error statistic is computed (mean absolute error over the n
single-qubit <Z_q>, against the exact value of the respective circuit).

Outputs: results/hardware_shotnoise_reference.json
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_hardware_shotnoise
"""
import json
import os

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_addon_cutting import partition_problem, generate_cutting_experiments

from lfqml.qiskit_cut import build_qnn_circuit, exact_expectations
from lfqml.qdial_physical import outcome_tables_from
from experiments.exp_hardware_budget import B_TOTAL, CONFIGS, N_INSTANCES, SEED, _observables

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "hardware_shotnoise_reference.json")
REPEATS = 2000


def run():
    rows = []
    for inst in range(N_INSTANCES):
        rng = np.random.default_rng(SEED + inst)              # same parameter stream as the device runs
        for n_A, n_B, k in CONFIGS:
            n = n_A + n_B
            obs_labels = _observables(n)
            params = rng.uniform(-np.pi, np.pi, 2 * (2 * n_A) + 2 * (2 * n_B))
            qc, labels = build_qnn_circuit(n_A, n_B, 2, k, params)
            exact = exact_expectations(qc, obs_labels)
            part = partition_problem(circuit=qc, partition_labels=labels, observables=SparsePauliOp(obs_labels).paulis)
            subexp, coeffs = generate_cutting_experiments(circuits=part.subcircuits, observables=part.subobservables,
                                                          num_samples=np.inf)
            a = np.array([c[0] for c in coeffs], dtype=float)
            n_circ = sum(len(c) for c in subexp.values())
            shots_rec = max(1, B_TOTAL // n_circ)
            tabs = outcome_tables_from(subexp, part.subobservables)
            (PA, VA), (PB, VB) = tabs["A"], tabs["B"]
            assert np.max(np.abs(np.einsum("i,io,io->o", a, PA @ VA.T, PB @ VB.T) - exact)) < 1e-9
            PA, PB = PA / PA.sum(1, keepdims=True), PB / PB.sum(1, keepdims=True)
            srng = np.random.default_rng([SEED, inst, k])
            err_rec = np.empty(REPEATS)
            for r in range(REPEATS):
                EA = srng.multinomial(shots_rec, PA) @ VA.T / shots_rec
                EB = srng.multinomial(shots_rec, PB) @ VB.T / shots_rec
                err_rec[r] = np.mean(np.abs(np.einsum("i,io,io->o", a, EA, EB) - exact))

            # fusion: the uncoupled circuit, B_TOTAL/2 shots per register
            qf, _ = build_qnn_circuit(n_A, n_B, 2, 0, params)
            exact_f = exact_expectations(qf, obs_labels)           # obs_labels[q] is Z on qubit q
            shots_fus = B_TOTAL // 2
            p = np.abs(Statevector(qf).data) ** 2                  # little-endian basis index
            b = np.arange(2 ** n)
            zsign = np.array([1.0 - 2.0 * ((b >> q) & 1) for q in range(n)])
            err_fus = np.empty(REPEATS)
            # each register is sampled separately; its marginal outcome distribution suffices
            bitsA = sum(((b >> q) & 1) << q for q in range(n_A))
            bitsB = sum(((b >> q) & 1) << (q - n_A) for q in range(n_A, n))
            pA = np.bincount(bitsA, weights=p, minlength=2 ** n_A); pB = np.bincount(bitsB, weights=p, minlength=2 ** n_B)
            zA = np.array([1.0 - 2.0 * ((np.arange(2 ** n_A) >> q) & 1) for q in range(n_A)])
            zB = np.array([1.0 - 2.0 * ((np.arange(2 ** n_B) >> q) & 1) for q in range(n_B)])
            assert np.max(np.abs(np.concatenate([zA @ pA, zB @ pB]) - exact_f)) < 1e-9
            for r in range(REPEATS):
                z = np.concatenate([zA @ srng.multinomial(shots_fus, pA / pA.sum()), zB @ srng.multinomial(shots_fus, pB / pB.sum())]) / shots_fus
                err_fus[r] = np.mean(np.abs(z - exact_f))
            rows.append({"k": k, "n_qubits": n, "instance": inst, "budget_total": B_TOTAL, "n_subexperiments": int(n_circ),
                         "shots_per_subexp": int(shots_rec), "shots_per_fusion_circ": int(shots_fus), "repeats": REPEATS,
                         "kappa_1norm": float(np.abs(a).sum()),
                         "err_recon_mean": float(err_rec.mean()), "err_recon_std": float(err_rec.std(ddof=1)),
                         "err_recon_q05": float(np.quantile(err_rec, 0.05)), "err_recon_q95": float(np.quantile(err_rec, 0.95)),
                         "err_fusion_mean": float(err_fus.mean()), "err_fusion_std": float(err_fus.std(ddof=1)),
                         "err_fusion_q05": float(np.quantile(err_fus, 0.05)), "err_fusion_q95": float(np.quantile(err_fus, 0.95))})
            print(f"k={k} inst={inst}: ideal-sampler recon {rows[-1]['err_recon_mean']:.4f} (5-95%: {rows[-1]['err_recon_q05']:.3f}-"
                  f"{rows[-1]['err_recon_q95']:.3f})  fusion {rows[-1]['err_fusion_mean']:.4f}", flush=True)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    dev = [json.load(open(os.path.join(RESULTS, f))) for f in ("hardware_budget_results.json", "hardware_qmi_budget.json")]
    print("\n k | ideal sampler recon / fusion | devices: first campaign recon / fusion | second campaign recon / fusion")
    for k in (1, 2, 3):
        ir = np.mean([r["err_recon_mean"] for r in rows if r["k"] == k]); ifu = np.mean([r["err_fusion_mean"] for r in rows if r["k"] == k])
        d = [(np.mean([r["err_recon"] for r in rs if r["k"] == k]), np.mean([r["err_fusion"] for r in rs if r["k"] == k])) for rs in dev]
        print(f" {k} | {ir:.3f} / {ifu:.4f} | {d[0][0]:.3f} / {d[0][1]:.3f} | {d[1][0]:.3f} / {d[1][1]:.3f}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    run()
