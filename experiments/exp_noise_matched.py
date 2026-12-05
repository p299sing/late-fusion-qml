"""
exp_noise_matched.py -- what does simulated device noise add to reconstruction, with matched controls?

exp_noise.py compares the error of a reconstructed <Z_0> (qiskit-addon-cutting, Aer sampler with a
noise model, 20,000 shots per subexperiment) with the error of the fusion feature <Z_0> of the
A-subcircuit.  Its fusion probe is evaluated with the Aer estimator, i.e. without shot noise and
without readout error, and it has no uncut reference, so it cannot tell how much of the
reconstruction error is (a) shot noise of the reconstruction, (b) the noise bias that the uncut
circuit would show as well, or (c) something that cutting adds.  This script reruns the same
instances (same seeds, parameters and inputs; 3+3 qubits, one layer, k = 1, 2, 3 cuts at phi = pi/2)
and measures, for the same observable Z_0 and with the same sampler-based execution:

  recon_noisy    reconstruction under the noise model, 20,000 shots per subexperiment (as exp_noise)
  recon_ideal    reconstruction with an ideal sampler at the same shots        -> its shot noise
  uncut_noisy    the uncut coupled circuit under the noise model, 10^6 shots   -> the noise bias
                 that any execution of this circuit carries
  fusion_noisy   the A-subcircuit run alone under the noise model, 10^6 shots  -> bias of the feature
  fusion_20k     the same at 20,000 shots
  fusion_estimator  the probe of exp_noise.py (estimator, no readout error)    -> reproduces it

Every error is |estimate - exact value of the respective noiseless circuit|.

Note on the FakeManilaV2 model: it is the noise model of a 5-qubit device applied without a layout
(circuits are only translated to its basis gates, as in exp_noise.py).  Gate errors are therefore
attached to qubits 0-4 and to the device's coupled pairs only, so the 6-qubit uncut circuit is not
executed under the same noise as the 3-qubit subcircuits; for that model only the comparison of
reconstruction with the fusion feature is like for like.  The depolarizing model is uniform.

Outputs: results/noise_matched_results.json (written row by row; rerunning resumes)
Run:  OMP_NUM_THREADS=1 python -m experiments.exp_noise_matched [--procs 6]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["QISKIT_PARALLEL"] = "FALSE"      # transpile() must not fork inside the pool workers

import argparse
import fcntl
import json
from multiprocessing import Pool

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector

from lfqml.qiskit_cut import (build_qnn_circuit, exact_expectations, reconstruct_via_qiskit,
                              simple_depolarizing_noise, fake_backend_noise, _param_count, _aer_sampler)
from experiments.exp_noise import subcircuit_noise_error

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "noise_matched_results.json")
N_A = N_B = 3
SHOTS, BIG = 20_000, 1_000_000
SEEDS = list(range(5))            # the instances of exp_noise.py


def _models():
    out = {"depolarizing": (simple_depolarizing_noise(), None)}
    fake = fake_backend_noise("FakeManilaV2")
    if fake is not None:
        out["fake_manila"] = (fake, list(fake.basis_gates))
    return out


def _sampled_z0(qc, nm, basis_gates, shots):
    """<Z_0> of circuit qc from a sampler run under noise model nm (readout error included)."""
    c = qc.copy(); c.measure_all()
    if basis_gates is not None:
        c = transpile(c, basis_gates=basis_gates, optimization_level=1)
    counts = _aer_sampler(shots, nm).run([c], shots=shots).result()[0].data.meas.get_counts()
    tot = sum(counts.values())
    return sum(v * (1.0 if b.replace(" ", "")[-1] == "0" else -1.0) for b, v in counts.items()) / tot


def one(job):
    mname, k, seed = job
    nm, bg = _models()[mname]
    rng = np.random.default_rng(seed)
    P = _param_count(N_A, N_B, 1)
    params = rng.uniform(-1, 1, P); x = rng.uniform(-1, 1, N_A + N_B)       # as exp_noise._row
    qc, labels = build_qnn_circuit(N_A, N_B, 1, k, params, phi=np.pi / 2, x=x)
    n = N_A + N_B
    obs = ["I" * (n - 1) + "Z"]                                              # Z on qubit 0
    exact = exact_expectations(qc, obs)[0]
    row = {"noise": mname, "n_cuts": k, "seed": seed, "exact_coupled": float(exact)}
    row["err_recon_noisy"] = float(abs(reconstruct_via_qiskit(qc, labels, obs, shots=SHOTS, noise_model=nm, basis_gates=bg)[0][0] - exact))
    row["err_recon_ideal"] = float(abs(reconstruct_via_qiskit(qc, labels, obs, shots=SHOTS, noise_model=None, basis_gates=bg)[0][0] - exact))
    row["err_uncut_noisy"] = float(abs(_sampled_z0(qc, nm, bg, BIG) - exact))
    # the A-subcircuit run alone: gates of the uncoupled circuit that act inside register A
    qf, _ = build_qnn_circuit(N_A, N_B, 1, 0, params, phi=np.pi / 2, x=x)
    qa = QuantumCircuit(N_A)
    for inst in qf.data:
        qargs = [qf.find_bit(q).index for q in inst.qubits]
        if all(q < N_A for q in qargs):
            qa.append(inst.operation, qargs)
    exact_a = float(Statevector(qa).expectation_value(SparsePauliOp("I" * (N_A - 1) + "Z")).real)
    row["exact_fusion"] = exact_a
    row["err_fusion_noisy"] = float(abs(_sampled_z0(qa, nm, bg, BIG) - exact_a))
    row["err_fusion_20k"] = float(abs(_sampled_z0(qa, nm, bg, SHOTS) - exact_a))
    row["err_fusion_estimator"] = float(subcircuit_noise_error(N_A, N_B, params, x[:N_A], nm, basis_gates=bg))
    print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()}, flush=True)
    with open(OUT + ".lock", "w") as lk:                # several workers append to the same file
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = json.load(open(OUT)) if os.path.exists(OUT) else []
        rows.append(row)
        with open(OUT, "w") as f:
            json.dump(rows, f, indent=1)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    done = {(r["noise"], r["n_cuts"], r["seed"]) for r in json.load(open(OUT))} if os.path.exists(OUT) else set()
    jobs = [(m, k, s) for m in _models() for k in (1, 2, 3) for s in SEEDS if (m, k, s) not in done]
    if jobs:
        with Pool(min(args.procs, len(jobs))) as pool:
            pool.map(one, jobs, chunksize=1)
    rows = sorted(json.load(open(OUT)), key=lambda r: (r["noise"], r["n_cuts"], r["seed"]))
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print("\nmean error over seeds: recon noisy | recon ideal sampler | uncut noisy | fusion noisy | fusion 20k | fusion estimator probe")
    for m in sorted(set(r["noise"] for r in rows)):
        for k in (1, 2, 3):
            rs = [r for r in rows if r["noise"] == m and r["n_cuts"] == k]
            f = lambda key: np.mean([r[key] for r in rs])
            print(f"  {m:13s} k={k}: {f('err_recon_noisy'):.4f} | {f('err_recon_ideal'):.4f} | {f('err_uncut_noisy'):.4f} | "
                  f"{f('err_fusion_noisy'):.4f} | {f('err_fusion_20k'):.4f} | {f('err_fusion_estimator'):.4f}")
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
