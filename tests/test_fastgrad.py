"""
test_fastgrad.py -- lfqml.fastgrad reproduces lfqml.train's models and has exact gradients.

Checks, for both ansatz families and several register sizes / cut counts:
  1. CoupledCircuit.features == train.b0_feature_matrix (gate-by-gate statevector)  to 1e-10
  2. ProductCircuit.features == cutting.subcircuit_raw_features                     to 1e-10
  3. CoupledCircuit.cut_entropy == metrics.mean_cut_entanglement                    to 1e-8
  4. the analytic gradient of every trainer's loss == central finite differences    (rel. 1e-6)
  5. the trainers' losses at the initial point equal the train.py definitions
Run:  python -m tests.test_fastgrad
"""
import numpy as np
from dataclasses import replace

from lfqml import cutting, fastgrad as fg, qsim
from lfqml.circuits import QNNConfig, default_observables, init_params, param_count, prepare
from lfqml.fusion import _bce, _sigmoid
from lfqml.metrics import mean_cut_entanglement
from lfqml.train import b0_feature_matrix, _mlp_forward


def _check_features():
    rng = np.random.default_rng(0)
    worst = 0.0
    for ansatz in ("A", "B"):
        for (nA, nB, depth, k, train_c) in [(1, 1, 2, 1, True), (2, 2, 2, 2, True), (2, 2, 1, 1, False),
                                             (3, 2, 2, 2, True), (3, 3, 2, 3, True), (4, 4, 1, 4, True)]:
            cfg = QNNConfig(n_A=nA, n_B=nB, depth=depth, n_cuts=k, trainable_coupling=train_c, ansatz=ansatz)
            theta = rng.uniform(-np.pi, np.pi, param_count(cfg))
            X = rng.uniform(-np.pi / 2, np.pi / 2, (5, cfg.n))
            ref = b0_feature_matrix(cfg, theta, X, default_observables(cfg))
            got = fg.CoupledCircuit(cfg, X, chunk=2).features(theta)
            worst = max(worst, float(np.max(np.abs(ref - got))))
            # cut entropy
            pre = [prepare(cfg, theta, x) for x in X]
            s_ref = mean_cut_entanglement(cfg, pre)
            s_got = float(np.mean(fg.CoupledCircuit(cfg, X).cut_entropy(theta)))
            assert abs(s_ref - s_got) < 1e-8, (ansatz, nA, nB, s_ref, s_got)
            # product circuit
            cfg0 = replace(cfg, trainable_coupling=False, coupling_init=0.0)
            q = rng.uniform(-np.pi, np.pi, param_count(cfg0))
            refp = np.array([cutting.subcircuit_raw_features(prepare(cfg0, q, x)) for x in X])
            gotp = fg.ProductCircuit(cfg, X).features(q)
            worst = max(worst, float(np.max(np.abs(refp - gotp))))
    assert worst < 1e-10, worst
    return worst


def _fd(fun, z, h=1e-6):
    g = np.zeros_like(z)
    for i in range(len(z)):
        zp, zm = z.copy(), z.copy()
        zp[i] += h; zm[i] -= h
        g[i] = (fun(zp)[0] - fun(zm)[0]) / (2 * h)
    return g


def _capture(trainer, *args, **kw):
    """Grab the (loss, grad) closure a trainer hands to L-BFGS-B, without training."""
    box = {}
    orig = fg._minimise

    def fake(fun, z0, maxiter, gtol, ftol, callback=None):
        box["fun"], box["z0"] = fun, z0
        return z0, {"loss": float(fun(z0)[0]), "nit": 0, "nfev": 1, "status": 0, "message": "",
                    "converged": True, "grad_inf": 0.0, "seconds": 0.0}
    fg._minimise = fake
    try:
        trainer(*args, **kw)
    finally:
        fg._minimise = orig
    return box["fun"], box["z0"]


def _check_gradients():
    rng = np.random.default_rng(1)
    worst = 0.0
    for ansatz in ("A", "B"):
        for (nA, nB, k) in [(2, 2, 2), (3, 2, 1), (3, 3, 3)]:
            # ansatz B is used with a FIXED coupling angle pi/2 in the paper; cover both cases
            fixed = dict(trainable_coupling=False, coupling_init=np.pi / 2) if (ansatz == "B" and k != 1) else \
                dict(trainable_coupling=True)
            cfg = QNNConfig(n_A=nA, n_B=nB, depth=2, n_cuts=k, ansatz=ansatz, **fixed)
            X = rng.uniform(-np.pi / 2, np.pi / 2, (9, cfg.n))
            y = rng.integers(0, 2, 9).astype(float)
            cases = [(fg.train_coupled, dict(head="linear")), (fg.train_coupled, dict(head="mlp", hidden=3)),
                     (fg.train_fusion, dict(hidden=3)), (fg.train_fusion, dict(hidden=3, products=True)),
                     (fg.train_kawase_sum, {})]
            for trainer, kw in cases:
                fun, z0 = _capture(trainer, cfg, X, y, seed=3, **kw)
                z = z0 + 0.3 * rng.standard_normal(len(z0))          # away from the special initial point
                g = fun(z)[1]
                gn = _fd(fun, z)
                err = float(np.max(np.abs(g - gn)) / (1e-12 + np.max(np.abs(gn))))
                worst = max(worst, err)
                assert err < 1e-6, (ansatz, nA, nB, k, trainer.__name__, kw, err)
    return worst


def _check_losses():
    """The fastgrad objectives equal the train.py objectives at the same point."""
    rng = np.random.default_rng(2)
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, trainable_coupling=True)
    X = rng.uniform(-np.pi / 2, np.pi / 2, (12, 4)); y = rng.integers(0, 2, 12).astype(float)
    worst = 0.0
    # coupled, linear head (train.train_qnn.loss)
    fun, z0 = _capture(fg.train_coupled, cfg, X, y, seed=5, head="linear")
    z = z0 + 0.2 * rng.standard_normal(len(z0))
    P = param_count(cfg); obs = default_observables(cfg); d = len(obs)
    F = b0_feature_matrix(cfg, z[:P], X, obs)
    ref = _bce(_sigmoid(F @ z[P:P + d] + z[P + d]), y) + 1e-3 * float(z[P:P + d] @ z[P:P + d]) + 1e-4 * float(z[:P] @ z[:P])
    worst = max(worst, abs(ref - fun(z)[0]))
    # uncoupled fusion (train.train_fusion_independent.loss) -- and the same initial point
    cfg0 = replace(cfg, trainable_coupling=False, coupling_init=0.0)
    fun, z0 = _capture(fg.train_fusion, cfg, X, y, seed=5, hidden=8)
    P0 = param_count(cfg0)
    z0_ref = np.concatenate([init_params(cfg0, seed=5), 0.1 * np.random.default_rng(5).standard_normal(4 * 8 + 17)])
    assert np.array_equal(z0, z0_ref)
    z = z0 + 0.2 * rng.standard_normal(len(z0))
    Fq = np.array([cutting.subcircuit_raw_features(prepare(cfg0, z[:P0], x), paulis=(qsim.Z,)) for x in X])
    ref = _bce(_mlp_forward(z[P0:], Fq, 4, 8), y) + 1e-4 * float(z[:P0] @ z[:P0]) + 1e-4 * float(z[P0:] @ z[P0:])
    worst = max(worst, abs(ref - fun(z)[0]))
    # Kawase sum (train.train_kawase.loss)
    fun, z0 = _capture(fg.train_kawase_sum, cfg, X, y, seed=5)
    z = z0 + 0.2 * rng.standard_normal(len(z0))
    s = np.array([cutting.subcircuit_raw_features(prepare(cfg0, z[:P0], x)).sum() for x in X])
    ref = _bce(_sigmoid(z[P0] * s + z[P0 + 1]), y) + 1e-4 * float(z[:P0] @ z[:P0])
    worst = max(worst, abs(ref - fun(z)[0]))
    assert worst < 1e-12, worst
    return worst


def _check_threads():
    """Thread-pool evaluation equals the serial one."""
    rng = np.random.default_rng(4)
    cfg = QNNConfig(n_A=3, n_B=3, depth=2, n_cuts=3, trainable_coupling=True)
    X = rng.uniform(-np.pi / 2, np.pi / 2, (11, cfg.n)); y = rng.integers(0, 2, 11).astype(float)
    theta = rng.uniform(-np.pi, np.pi, param_count(cfg)); w = rng.standard_normal(cfg.n + cfg.n_cuts)

    def head(F, sl):
        l, dz = fg._bce_parts(F @ w, y[sl], len(y))
        return l, dz[:, None] * w[None, :], F.T @ dz
    a = fg.CoupledCircuit(cfg, X, chunk=11).loss_grad(theta, head)
    b = fg.CoupledCircuit(cfg, X, chunk=2, workers=4).loss_grad(theta, head)
    d = max(abs(a[0] - b[0]), float(np.max(np.abs(a[1] - b[1]))), float(np.max(np.abs(a[2] - b[2]))))
    assert d < 1e-12, d
    return d


def _check_restart():
    """train_coupled(z0=...): the default start given explicitly reproduces the run, and a run
    continued from a saved iterate does not end above the loss it started from."""
    rng = np.random.default_rng(5)
    cfg = QNNConfig(n_A=2, n_B=2, depth=2, n_cuts=2, trainable_coupling=True)
    X = rng.uniform(-np.pi / 2, np.pi / 2, (24, cfg.n)); y = (X[:, 0] * X[:, 2] > 0).astype(float)
    a = fg.train_coupled(cfg, X, y, seed=3, maxiter=12)
    d = len(a.head) - 1
    start = np.concatenate([init_params(cfg, seed=3), np.zeros(d + 1)])
    b = fg.train_coupled(cfg, X, y, seed=3, maxiter=12, z0=start)
    same = max(float(np.max(np.abs(a.params - b.params))), float(np.max(np.abs(a.head - b.head))))
    assert same == 0.0, same
    c = fg.train_coupled(cfg, X, y, seed=3, maxiter=5000, z0=np.concatenate([a.params, a.head]))
    assert c.history["converged"] and c.history["loss"] <= a.history["loss"] + 1e-12, (c.history, a.history["loss"])
    return a.history["loss"] - c.history["loss"]


if __name__ == "__main__":
    print(f"features / entropy vs gate-by-gate simulator: max |diff| = {_check_features():.2e}")
    print(f"analytic vs central-difference gradients:     max rel err = {_check_gradients():.2e}")
    print(f"objectives vs train.py definitions:           max |diff| = {_check_losses():.2e}")
    print(f"thread-pool vs serial evaluation:             max |diff| = {_check_threads():.2e}")
    print(f"continuing from a saved iterate:              loss decrease = {_check_restart():.2e}")
    print("OK")
