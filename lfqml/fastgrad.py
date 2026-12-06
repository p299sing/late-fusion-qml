"""
fastgrad.py -- exact-gradient (reverse-mode) trainers for the two-register QNN.

Why this module exists (December 2026 revision)
-----------------------------------------------
lfqml/train.py optimises with L-BFGS-B and *finite-difference* gradients over a
gate-by-gate statevector.  That is transparent, but each iteration costs one
circuit sweep per parameter, which is why the uncut reference stopped at 14
qubits and why iteration budgets differed between models.  Here the SAME models
(same circuits, features, heads, losses, penalties and initial points as
train.py) are evaluated in closed matrix form and differentiated analytically:

    Psi(x) = U_A  [ (psi_A(x) psi_B(x)^T) o D(phi) ]  U_B^T ,
    psi_A(x) = V_A e_A(x),   D[a,b] = exp(-i phi/2 * sum_j z_{a_j}(a) z_{b_j}(b)),

with V_A, U_A the pre-/post-coupling local unitaries (2^{n_A} x 2^{n_A}), e_A(x)
the angle-encoded product state and D the diagonal of the k RZZ(phi) cross gates.
The amplitudes are a 2^{n_A} x 2^{n_B} matrix, so one forward pass is two matrix
products and the reverse pass five more; nothing is ever applied gate by gate to
the 2^n-dimensional state.  The gradient is exact (checked against central
differences in tests/test_fastgrad.py), so L-BFGS-B can be run to its own
convergence criterion.

Feature and loss definitions are identical to train.py:
  coupled reference   features <Z_q> (all qubits) + <Z_a Z_b> (cross pairs)
                      linear head : BCE + l2*|w|^2 + 1e-4*|theta|^2      (train_qnn)
                      MLP head    : BCE + 1e-4*|theta|^2 + 1e-4*|mlp|^2  (matched-head control)
  uncoupled fusion    features <Z_q> of the two product circuits
                      MLP head    : BCE + 1e-4*|q|^2 + 1e-4*|mlp|^2      (train_fusion_independent)
                      optional cross-register products m_A[i]*m_B[j] appended to the head input
  Kawase sum          scale*sum(<Z_q>) + bias : BCE + 1e-4*|q|^2         (train_kawase)

Public API
----------
  train_coupled(cfg, X, y, seed, head="linear"|"mlp", hidden=8, maxiter=...)
  train_fusion(cfg, X, y, seed, hidden=8, products=False, maxiter=...)
  train_kawase_sum(cfg, X, y, seed, maxiter=...)
each returning a FastModel with .predict_proba(X), .features(X), .history
(loss, nit, nfev, status, message, grad_inf, seconds).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np
from scipy.optimize import minimize

from . import qsim
from .circuits import QNNConfig, ANSATZ_FAMILIES, init_params, param_count, _slice

_EPS = 1e-9                      # the clip used by fusion._bce
_ZCLIP = float(np.log((1 - _EPS) / _EPS))   # |z| beyond this -> p is clipped, zero gradient

# rotation generators of each ansatz family: R(theta) = exp(-i theta P / 2)
_FAMILY = {"A": ("Y", "Z", "cz", True), "B": ("X", "Y", "cx", False)}
_ROT = {"X": qsim.rx, "Y": qsim.ry, "Z": qsim.rz}
_PAULI = {"X": qsim.X, "Y": qsim.Y, "Z": qsim.Z}
for _name, (_r1, _r2, _ent, _wrap) in _FAMILY.items():     # stay in lock-step with circuits.py
    _f1, _f2, _g, _w = ANSATZ_FAMILIES[_name]
    assert _f1 is _ROT[_r1] and _f2 is _ROT[_r2] and _w == _wrap
    assert _g is (qsim.CZ if _ent == "cz" else qsim.CX)


# --------------------------------------------------------------------------- #
# Bit tables and elementary operations on (2^n, m) arrays (rows = basis index)
# --------------------------------------------------------------------------- #
def z_signs(n: int) -> np.ndarray:
    """(n, 2^n) table z_q(a) = +1/-1; qubit 0 is the most significant bit (qsim)."""
    a = np.arange(2 ** n)
    return np.array([1.0 - 2.0 * ((a >> (n - 1 - q)) & 1) for q in range(n)])


def _apply_1q_rows(T: np.ndarray, G: np.ndarray, q: int, n: int) -> np.ndarray:
    m = T.shape[1]
    t = T.reshape(2 ** q, 2, 2 ** (n - q - 1), m)
    out = np.empty(t.shape, dtype=complex)
    out[:, 0] = G[0, 0] * t[:, 0] + G[0, 1] * t[:, 1]
    out[:, 1] = G[1, 0] * t[:, 0] + G[1, 1] * t[:, 1]
    return out.reshape(2 ** n, m)


def _program(n_reg: int, depth: int, ansatz: str):
    """Gate list of circuits.local_var_layer, in application order."""
    r1, r2, ent, wrap = _FAMILY[ansatz]
    a = np.arange(2 ** n_reg)
    bit = lambda q: (a >> (n_reg - 1 - q)) & 1
    steps, idx = [], 0
    for _ in range(depth):
        for q in range(n_reg):
            steps.append(("rot", r1, q, idx)); idx += 1
            steps.append(("rot", r2, q, idx)); idx += 1
        pairs = [(q, q + 1) for q in range(n_reg - 1)]
        if wrap and n_reg > 2:
            pairs.append((n_reg - 1, 0))
        for (c, t) in pairs:
            if ent == "cz":
                steps.append(("diag", (1.0 - 2.0 * (bit(c) & bit(t)))[:, None]))
            else:                                       # CX: |a> -> |a with bit t flipped if bit c set>
                steps.append(("perm", np.where(bit(c) == 1, a ^ (1 << (n_reg - 1 - t)), a)))
    return steps


def _build_unitary(block: np.ndarray, n_reg: int, steps) -> np.ndarray:
    U = np.eye(2 ** n_reg, dtype=complex)
    for st in steps:
        if st[0] == "rot":
            U = _apply_1q_rows(U, _ROT[st[1]](block[st[3]]), st[2], n_reg)
        elif st[0] == "diag":
            U = U * st[1]
        else:
            U = U[st[1]]
    return U


def _unitary_vjp(Ubar: np.ndarray, U: np.ndarray, block: np.ndarray, n_reg: int, steps) -> np.ndarray:
    """Gradient of L w.r.t. the block angles, given Ubar = dL/dU* (dL = 2 Re tr(Ubar^dag dU))."""
    grad = np.zeros(len(block))
    F, Bt = U.copy(), np.conj(Ubar)
    for st in reversed(steps):
        if st[0] == "rot":
            _, lab, q, idx = st
            KF = _apply_1q_rows(F, -0.5j * _PAULI[lab], q, n_reg)
            grad[idx] = 2.0 * float(np.real(np.sum(Bt * KF)))
            G = _ROT[lab](block[idx])
            F = _apply_1q_rows(F, G.conj().T, q, n_reg)
            Bt = _apply_1q_rows(Bt, G.T, q, n_reg)
        elif st[0] == "diag":
            F = F * st[1]; Bt = Bt * st[1]
        else:
            F = F[st[1]]; Bt = Bt[st[1]]
    return grad


def _encode(X: np.ndarray, n_reg: int) -> np.ndarray:
    """(N, 2^n_reg) real product states  prod_q RY(x_q)|0>  (circuits.encode)."""
    X = np.atleast_2d(X)
    e = np.ones((len(X), 1))
    for q in range(n_reg):
        v = np.stack([np.cos(X[:, q] / 2), np.sin(X[:, q] / 2)], axis=1)
        e = (e[:, :, None] * v[:, None, :]).reshape(len(X), -1)
    return e


# --------------------------------------------------------------------------- #
# The two circuit models
# --------------------------------------------------------------------------- #
class _Circuit:
    """Shared bookkeeping for one QNNConfig and one data matrix."""

    def __init__(self, cfg: QNNConfig, X: np.ndarray):
        self.cfg, self.X = cfg, np.atleast_2d(np.asarray(X, dtype=float))
        self.nA, self.nB = cfg.n_A, cfg.n_B
        self.dA, self.dB = 2 ** cfg.n_A, 2 ** cfg.n_B
        self.eA = _encode(self.X[:, :cfg.n_A], cfg.n_A)
        self.eB = _encode(self.X[:, cfg.n_A:], cfg.n_B)
        self.ZA, self.ZB = z_signs(cfg.n_A), z_signs(cfg.n_B)
        self.progA = _program(cfg.n_A, cfg.depth, cfg.ansatz)
        self.progB = _program(cfg.n_B, cfg.depth, cfg.ansatz)
        self.sl = _slice(cfg)

    def _unitaries(self, theta):
        s = self.sl
        blocks = {k: theta[slice(*s[k])] for k in ("pre_A", "pre_B", "post_A", "post_B")}
        U = {"pre_A": _build_unitary(blocks["pre_A"], self.nA, self.progA),
             "post_A": _build_unitary(blocks["post_A"], self.nA, self.progA),
             "pre_B": _build_unitary(blocks["pre_B"], self.nB, self.progB),
             "post_B": _build_unitary(blocks["post_B"], self.nB, self.progB)}
        return blocks, U

    def _block_grads(self, theta, blocks, U, Ubar):
        g = np.zeros(len(theta))
        for name, n_reg, prog in (("pre_A", self.nA, self.progA), ("post_A", self.nA, self.progA),
                                  ("pre_B", self.nB, self.progB), ("post_B", self.nB, self.progB)):
            g[slice(*self.sl[name])] = _unitary_vjp(Ubar[name], U[name], blocks[name], n_reg, prog)
        return g


class CoupledCircuit(_Circuit):
    """Uncut circuit with k RZZ(phi) cross gates; features <Z_q> and <Z_a Z_b>."""

    def __init__(self, cfg: QNNConfig, X, chunk: int | None = None, workers: int = 1):
        """chunk: inputs per batch (default: ~256 MB per work array).  workers > 1 evaluates the
        batches in a thread pool (numpy releases the GIL in its linear algebra), which is how the
        16- and 20-qubit references are trained; the result is identical up to summation order."""
        super().__init__(cfg, X)
        self.workers = max(1, int(workers))
        pairs = [(a, b - cfg.n_A) for (a, b) in cfg.cross_pairs]
        self.ZAp = np.array([self.ZA[a] for a, _ in pairs])          # (k, dA)
        self.ZBp = np.array([self.ZB[b] for _, b in pairs])          # (k, dB)
        self.S = self.ZAp.T @ self.ZBp                               # (dA, dB) sum_j z z
        self.n_feat = cfg.n + cfg.n_cuts
        if chunk is None:                                            # ~256 MB of complex128 per array
            chunk = max(1, int(2 ** 24 // (self.dA * self.dB)))
        self.chunk = chunk

    def _phi(self, theta):
        return float(theta[self.sl["coupling"][0]]) if self.cfg.trainable_coupling else self.cfg.coupling_init

    def _forward(self, U, D, sl):
        psiA = self.eA[sl] @ (U["pre_A"].T)                          # (m, dA)
        psiB = self.eB[sl] @ (U["pre_B"].T)
        M = psiA[:, :, None] * psiB[:, None, :] * D[None]
        Lm = U["post_A"] @ M                                         # U_A M
        Psi = Lm @ U["post_B"].T
        P = Psi.real ** 2 + Psi.imag ** 2
        F = np.hstack([P.sum(2) @ self.ZA.T, P.sum(1) @ self.ZB.T,
                       np.einsum("ja,nab,jb->nj", self.ZAp, P, self.ZBp, optimize=True)])
        return psiA, psiB, M, Lm, Psi, F

    def features(self, theta) -> np.ndarray:
        _, U = self._unitaries(theta)
        D = np.exp(-0.5j * self._phi(theta) * self.S)
        out = np.empty((len(self.X), self.n_feat))
        slices = [slice(i, i + self.chunk) for i in range(0, len(self.X), self.chunk)]

        def run(sl):
            out[sl] = self._forward(U, D, sl)[-1]
        if self.workers > 1 and len(slices) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(run, slices))
        else:
            for sl in slices:
                run(sl)
        return out

    def _chunk_backward(self, sl, U, D, Dc, UAh, UBc, head):
        """Forward and reverse pass for the inputs in `sl`; returns the partial sums."""
        psiA, psiB, M, Lm, Psi, F = self._forward(U, D, sl)
        l, g, hg = head(F, sl)
        nA, nB = self.nA, self.nB
        G = ((g[:, :nA] @ self.ZA)[:, :, None] + (g[:, nA:nA + nB] @ self.ZB)[:, None, :]
             + np.einsum("nj,ja,jb->nab", g[:, nA + nB:], self.ZAp, self.ZBp, optimize=True))
        Psib = G * Psi
        R = M @ U["post_B"].T                                    # M U_B^T
        part = {"post_A": np.einsum("nab,ncb->ac", Psib, np.conj(R), optimize=True),
                "post_B": np.einsum("nab,nac->bc", Psib, np.conj(Lm), optimize=True)}
        Mb = UAh @ Psib @ UBc
        phibar = float(np.sum(np.imag(np.conj(Mb) * M) * self.S[None])) if self.cfg.trainable_coupling else 0.0
        Mb = Mb * Dc[None]
        psiAb = np.einsum("nab,nb->na", Mb, np.conj(psiB), optimize=True)
        psiBb = np.einsum("nab,na->nb", Mb, np.conj(psiA), optimize=True)
        part["pre_A"] = psiAb.T @ self.eA[sl]
        part["pre_B"] = psiBb.T @ self.eB[sl]
        return l, hg, part, phibar

    def loss_grad(self, theta, head):
        """head(F, idx) -> (loss_sum, dL/dF, head_grad).  Returns (loss, dL/dtheta, head_grad)."""
        blocks, U = self._unitaries(theta)
        D = np.exp(-0.5j * self._phi(theta) * self.S)
        Dc = np.conj(D)
        UAh, UBc = U["post_A"].conj().T, U["post_B"].conj()
        slices = [slice(i, i + self.chunk) for i in range(0, len(self.X), self.chunk)]
        run = lambda sl: self._chunk_backward(sl, U, D, Dc, UAh, UBc, head)
        if self.workers > 1 and len(slices) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.workers) as ex:
                parts = list(ex.map(run, slices))
        else:
            parts = [run(sl) for sl in slices]
        Ubar = {k: np.zeros_like(v) for k, v in U.items()}
        phibar, loss, hgrad = 0.0, 0.0, 0.0
        for l, hg, part, pb in parts:
            loss += l; hgrad = hgrad + hg; phibar += pb
            for k in Ubar:
                Ubar[k] += part[k]
        grad = self._block_grads(theta, blocks, U, Ubar)
        if self.cfg.trainable_coupling:
            grad[self.sl["coupling"][0]] = phibar
        return loss, grad, hgrad

    def cut_entropy(self, theta) -> np.ndarray:
        """Entanglement entropy (bits) across A:B of the output state, per input."""
        _, U = self._unitaries(theta)
        D = np.exp(-0.5j * self._phi(theta) * self.S)
        out = np.empty(len(self.X))
        for i in range(0, len(self.X), self.chunk):
            sl = slice(i, i + self.chunk)
            psiA = self.eA[sl] @ U["pre_A"].T; psiB = self.eB[sl] @ U["pre_B"].T
            M = psiA[:, :, None] * psiB[:, None, :] * D[None]        # local post layers do not change S_A
            sv = np.linalg.svd(M, compute_uv=False) ** 2
            sv = np.where(sv > 1e-12, sv, 1.0)
            out[sl] = -np.sum(sv * np.log2(sv), axis=1)
        return out


class ProductCircuit(_Circuit):
    """The two subcircuits with NO coupling gate; features <Z_q> of each (late fusion)."""

    def __init__(self, cfg: QNNConfig, X):
        super().__init__(replace(cfg, trainable_coupling=False, coupling_init=0.0), X)
        self.n_feat = self.cfg.n

    def _forward(self, U):
        WA, WB = U["post_A"] @ U["pre_A"], U["post_B"] @ U["pre_B"]
        psiA, psiB = self.eA @ WA.T, self.eB @ WB.T
        F = np.hstack([(psiA.real ** 2 + psiA.imag ** 2) @ self.ZA.T,
                       (psiB.real ** 2 + psiB.imag ** 2) @ self.ZB.T])
        return psiA, psiB, F

    def features(self, theta) -> np.ndarray:
        return self._forward(self._unitaries(theta)[1])[-1]

    def loss_grad(self, theta, head):
        blocks, U = self._unitaries(theta)
        psiA, psiB, F = self._forward(U)
        loss, g, hgrad = head(F, slice(None))
        WAb = ((g[:, :self.nA] @ self.ZA) * psiA).T @ self.eA        # dL/dW_A*, W_A = U_A V_A
        WBb = ((g[:, self.nA:] @ self.ZB) * psiB).T @ self.eB
        Ubar = {"post_A": WAb @ U["pre_A"].conj().T, "pre_A": U["post_A"].conj().T @ WAb,
                "post_B": WBb @ U["pre_B"].conj().T, "pre_B": U["post_B"].conj().T @ WBb}
        return loss, self._block_grads(theta, blocks, U, Ubar), hgrad


# --------------------------------------------------------------------------- #
# Heads (value, dL/dF and dL/dhead for a chunk of rows)
# --------------------------------------------------------------------------- #
def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _bce_parts(z, y, n_total):
    """Sum of BCE terms / n_total and dL/dz, replicating fusion._bce (p clipped to [eps, 1-eps])."""
    p = np.clip(_sig(z), _EPS, 1 - _EPS)
    loss = float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))) / n_total
    dz = np.where(np.abs(z) < _ZCLIP, (p - y) / n_total, 0.0)
    return loss, dz


def _products(F, nA, nB):
    A, B = F[:, :nA], F[:, nA:nA + nB]
    return np.hstack([F, (A[:, :, None] * B[:, None, :]).reshape(len(F), nA * nB)])


def _products_vjp(gext, F, nA, nB):
    A, B = F[:, :nA], F[:, nA:nA + nB]
    gp = gext[:, nA + nB:].reshape(len(F), nA, nB)
    g = gext[:, :nA + nB].copy()
    g[:, :nA] += np.einsum("nij,nj->ni", gp, B)
    g[:, nA:] += np.einsum("nij,ni->nj", gp, A)
    return g


def _mlp_unpack(mp, d, h):
    return mp[:d * h].reshape(d, h), mp[d * h:d * h + h], mp[d * h + h:d * h + 2 * h], mp[d * h + 2 * h]


def _mlp_forward(mp, F, d, h):
    W1, b1, W2, b2 = _mlp_unpack(mp, d, h)
    return _sig(np.tanh(F @ W1 + b1) @ W2 + b2)


# --------------------------------------------------------------------------- #
# Trained-model container and the three trainers
# --------------------------------------------------------------------------- #
@dataclass
class FastModel:
    kind: str                 # "coupled-linear" | "coupled-mlp" | "fusion-mlp" | "kawase"
    cfg: QNNConfig
    params: np.ndarray        # quantum parameters
    head: np.ndarray          # head parameters ([w|b], MLP vector, or [scale, bias])
    hidden: int
    products: bool
    history: dict

    def features(self, X) -> np.ndarray:
        circ = CoupledCircuit(self.cfg, X) if self.kind.startswith("coupled") else ProductCircuit(self.cfg, X)
        return circ.features(self.params)

    def head_inputs(self, X) -> np.ndarray:
        F = self.features(X)
        return _products(F, self.cfg.n_A, self.cfg.n_B) if self.products else F

    def predict_proba_from_features(self, F) -> np.ndarray:
        if self.kind == "coupled-linear":
            return _sig(F @ self.head[:-1] + self.head[-1])
        if self.kind == "kawase":
            return _sig(self.head[0] * F.sum(1) + self.head[1])
        return _mlp_forward(self.head, F, F.shape[1], self.hidden)

    def predict_proba(self, X) -> np.ndarray:
        return self.predict_proba_from_features(self.head_inputs(X))

    def cut_entropy(self, X) -> float:
        assert self.kind.startswith("coupled")
        return float(np.mean(CoupledCircuit(self.cfg, X).cut_entropy(self.params)))


def _minimise(fun, z0, maxiter, gtol, ftol, callback=None):
    t0 = time.time()
    res = minimize(fun, z0, jac=True, method="L-BFGS-B", callback=callback,
                   options={"maxiter": maxiter, "maxfun": 20 * maxiter + 1000, "gtol": gtol, "ftol": ftol})
    msg = res.message if isinstance(res.message, str) else res.message.decode()
    hist = {"loss": float(res.fun), "nit": int(res.nit), "nfev": int(res.nfev), "status": int(res.status),
            "message": msg, "converged": bool(res.status == 0),
            "grad_inf": float(np.max(np.abs(res.jac))), "seconds": time.time() - t0}
    return res.x, hist


def train_coupled(cfg: QNNConfig, X, y, seed: int = 0, head: str = "linear", hidden: int = 8,
                  l2: float = 1e-3, maxiter: int = 150, gtol: float = 1e-5, ftol: float = 2.2e-9,
                  chunk: int | None = None, workers: int = 1, callback=None, z0=None) -> FastModel:
    """Coupled (uncut) reference.  head="linear" is train.train_qnn's model and loss;
    head="mlp" gives the reference the same MLP head (and head penalty) as late fusion.
    z0, if given, replaces the initial point (used to continue an interrupted long run from a
    saved iterate; the default start is init_params(cfg, seed) with a zero or random head)."""
    y = np.asarray(y, dtype=float)
    z0_user = z0
    circ = CoupledCircuit(cfg, X, chunk=chunk, workers=workers)
    P, d, N = param_count(cfg), circ.n_feat, len(y)
    theta0 = init_params(cfg, seed=seed)
    if head == "linear":
        z0 = np.concatenate([theta0, np.zeros(d + 1)])
    else:
        z0 = np.concatenate([theta0, 0.1 * np.random.default_rng(seed).standard_normal(d * hidden + 2 * hidden + 1)])
    if z0_user is not None:
        assert len(z0_user) == len(z0)
        z0 = np.asarray(z0_user, dtype=float)

    def fun(z):
        theta, hp = z[:P], z[P:]
        if head == "linear":
            w, b = hp[:d], hp[d]

            def hd(F, sl):
                l, dz = _bce_parts(F @ w + b, y[sl], N)
                return l, dz[:, None] * w[None, :], np.concatenate([F.T @ dz, [dz.sum()]])
            loss, gth, ghd = circ.loss_grad(theta, hd)
            loss += l2 * float(w @ w) + 1e-4 * float(theta @ theta)
            ghd = ghd + np.concatenate([2 * l2 * w, [0.0]])
        else:
            def hd(F, sl):
                return _mlp_head(hp, F, y[sl], N, d, hidden)
            loss, gth, ghd = circ.loss_grad(theta, hd)
            loss += 1e-4 * float(theta @ theta) + 1e-4 * float(hp @ hp)
            ghd = ghd + 2e-4 * hp
        return loss, np.concatenate([gth + 2e-4 * theta, ghd])

    z, hist = _minimise(fun, z0, maxiter, gtol, ftol, callback=callback)
    return FastModel(kind=f"coupled-{head}", cfg=cfg, params=z[:P], head=z[P:], hidden=hidden,
                     products=False, history=hist)


def _mlp_head(mp, F, y, N, d, h):
    W1, b1, W2, b2 = _mlp_unpack(mp, d, h)
    a = np.tanh(F @ W1 + b1)
    l, dz = _bce_parts(a @ W2 + b2, y, N)
    da = (dz[:, None] * W2[None, :]) * (1 - a ** 2)
    ghd = np.concatenate([(F.T @ da).ravel(), da.sum(0), a.T @ dz, [dz.sum()]])
    return l, da @ W1.T, ghd


def train_fusion(cfg: QNNConfig, X, y, seed: int = 0, hidden: int = 8, products: bool = False,
                 maxiter: int = 150, gtol: float = 1e-5, ftol: float = 2.2e-9) -> FastModel:
    """Uncoupled late fusion (train.train_fusion_independent's model and loss).
    products=True appends the classical cross-register products m_A[i]*m_B[j] to the head input."""
    y = np.asarray(y, dtype=float)
    circ = ProductCircuit(cfg, X)
    cfg0, P, N = circ.cfg, param_count(circ.cfg), len(y)
    nA, nB = cfg0.n_A, cfg0.n_B
    d = cfg0.n + (nA * nB if products else 0)
    z0 = np.concatenate([init_params(cfg0, seed=seed),
                         0.1 * np.random.default_rng(seed).standard_normal(d * hidden + 2 * hidden + 1)])

    def fun(z):
        q, mp = z[:P], z[P:]

        def hd(F, sl):
            Fx = _products(F, nA, nB) if products else F
            l, gx, ghd = _mlp_head(mp, Fx, y[sl], N, d, hidden)
            return l, (_products_vjp(gx, F, nA, nB) if products else gx), ghd
        loss, gq, ghd = circ.loss_grad(q, hd)
        loss += 1e-4 * float(q @ q) + 1e-4 * float(mp @ mp)
        return loss, np.concatenate([gq + 2e-4 * q, ghd + 2e-4 * mp])

    z, hist = _minimise(fun, z0, maxiter, gtol, ftol)
    return FastModel(kind="fusion-mlp", cfg=cfg0, params=z[:P], head=z[P:], hidden=hidden,
                     products=products, history=hist)


def train_kawase_sum(cfg: QNNConfig, X, y, seed: int = 0, maxiter: int = 150,
                     gtol: float = 1e-5, ftol: float = 2.2e-9) -> FastModel:
    """Faithful Kawase baseline (train.train_kawase): uncoupled subcircuits trained through a
    parameter-free sum of expectation values with only a global scale and bias."""
    y = np.asarray(y, dtype=float)
    circ = ProductCircuit(cfg, X)
    cfg0, P, N = circ.cfg, param_count(circ.cfg), len(y)
    z0 = np.concatenate([init_params(cfg0, seed=seed), [1.0, 0.0]])

    def fun(z):
        q, scale, bias = z[:P], z[P], z[P + 1]

        def hd(F, sl):
            s = F.sum(1)
            l, dz = _bce_parts(scale * s + bias, y[sl], N)
            return l, np.repeat((dz * scale)[:, None], F.shape[1], axis=1), np.array([dz @ s, dz.sum()])
        loss, gq, ghd = circ.loss_grad(q, hd)
        return loss + 1e-4 * float(q @ q), np.concatenate([gq + 2e-4 * q, ghd])

    z, hist = _minimise(fun, z0, maxiter, gtol, ftol)
    return FastModel(kind="kawase", cfg=cfg0, params=z[:P], head=z[P:], hidden=0, products=False, history=hist)
