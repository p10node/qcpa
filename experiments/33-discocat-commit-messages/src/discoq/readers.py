"""Parser-free DisCoCat readers as parameterised quantum circuits — the circuit families lambeq's `spiders_reader`,
`stairs_reader` and `cups_reader` produce — on a numpy statevector kernel (validated against qcore's numpy backend).

Word state: |w> = RZ(c) RY(b) RZ(a) |0> with theta_w = (a, b, c): 3 parameters per vocabulary word, one qubit per word.
Every reader reduces the sentence to ONE sentence qubit; the class probabilities are softmax(beta * Bloch vector) of
that qubit, i.e. p_c ∝ exp(beta * <sigma_c>) for sigma = (X, Y, Z) — 3 classes from 3 expectation values, with one
trainable temperature beta (a 1-qubit sentence space is what lambeq's default ansatz gives sentence type s).

  spider (bag of words): word qubits merged into qubit 0 by Z-spider multiplication — CNOT(0 -> i) followed by
      post-selecting qubit i on |0>, so the sentence amplitudes are the products of the word amplitudes; commutative,
      hence order-invariant by construction.
  stairs (sequential): qubit t holds word t; a trainable combine box CRY(phi_t)(q_{t-1} -> q_t) then CNOT(q_{t-1} -> q_t)
      folds the running sentence state into the next word; the sentence qubit is the last one; order-sensitive.
  cups (adjacent contraction): the sentence qubit is word 0; words (1,2), (3,4), ... are contracted pairwise by a cup
      (CNOT, H, post-select |00>), a sentence padded to odd length with the |0> pad word; order-sensitive through the
      pairing. Post-selection sub-normalises the state; Bloch vectors are taken of the renormalised state.
Training: exact gradients by the parameter-shift rule (one gate occurrence at a time) + Adam; SPSA is also provided.
"""
from __future__ import annotations
import numpy as np

_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_PAULI = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], dtype=complex)]


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]])


def word_unitary(theta):
    a, b, c = theta; return _rz(c) @ _ry(b) @ _rz(a)


def apply_1q(psi, U, q, n):
    psi = psi.reshape([2] * n); psi = np.tensordot(U, psi, axes=([1], [q])); return np.moveaxis(psi, 0, q).reshape(-1)


def apply_cnot(psi, c, t, n):
    psi = psi.reshape([2] * n).copy(); idx1 = [slice(None)] * n; idx1[c] = 1
    sub = psi[tuple(idx1)]; tq = t if t < c else t - 1
    psi[tuple(idx1)] = np.flip(sub, axis=tq); return psi.reshape(-1)


def apply_cry(psi, phi, c, t, n):
    psi = psi.reshape([2] * n).copy(); idx1 = [slice(None)] * n; idx1[c] = 1; tq = t if t < c else t - 1
    sub = psi[tuple(idx1)]; psi[tuple(idx1)] = np.moveaxis(np.tensordot(_ry(phi), sub, axes=([1], [tq])), 0, tq); return psi.reshape(-1)


def project0(psi, q, n):
    P = psi.reshape([2] * n).copy(); idx = [slice(None)] * n; idx[q] = 1; P[tuple(idx)] = 0; return P.reshape(-1)


def moments(psi, q, n):
    """Unnormalised (<psi|X|psi>, <psi|Y|psi>, <psi|Z|psi>) of qubit q and the norm <psi|psi>: each is an expectation
    value of a fixed operator in the (possibly post-selected, sub-normalised) state, so the parameter-shift rule
    applies to each separately; the Bloch vector is their ratio."""
    N = np.array([np.vdot(psi, apply_1q(psi, P, q, n)).real for P in _PAULI]); D = float(np.vdot(psi, psi).real)
    return N, D


def bloch(psi, q, n):
    N, D = moments(psi, q, n)
    return N / D if D > 1e-14 else np.zeros(3)


def sentence_moments(kind: str, thetas, phi, n_words: int):
    """(N, D) of the sentence qubit for one angle triple PER POSITION."""
    if kind == "cups" and n_words % 2 == 0:
        thetas = list(thetas) + [np.zeros(3)]; n_words += 1          # pad word |0>
    n = max(2, n_words); psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1.0
    for t in range(n_words):
        psi = apply_1q(psi, word_unitary(thetas[t]), t, n)
    if kind == "spider":
        for t in range(1, n_words):
            psi = apply_cnot(psi, 0, t, n); psi = project0(psi, t, n)
        return moments(psi, 0, n)
    if kind == "stairs":
        for t in range(1, n_words):
            psi = apply_cry(psi, phi[t], t - 1, t, n); psi = apply_cnot(psi, t - 1, t, n)
        return moments(psi, n_words - 1, n)
    t = 1
    while t + 1 < n_words:
        psi = apply_cnot(psi, t, t + 1, n); psi = apply_1q(psi, _H, t, n); psi = project0(psi, t, n); psi = project0(psi, t + 1, n); t += 2
    return moments(psi, 0, n)


def sentence_bloch(kind: str, thetas, phi, n_words: int) -> np.ndarray:
    N, D = sentence_moments(kind, thetas, phi, n_words)
    return N / D if D > 1e-14 else np.zeros(3)


class Reader:
    def __init__(self, kind: str, vocab_size: int, L: int = 6, seed: int = 0, beta: float = 3.0):
        assert kind in ("spider", "stairs", "cups"); self.kind = kind; self.L = L; self.V = vocab_size
        rng = np.random.default_rng(seed)
        self.theta = rng.normal(0, 0.3, size=(vocab_size, 3)); self.phi = rng.normal(0, 0.3, size=L); self.beta = np.array([beta])
        self.n_params = self.theta.size + 1 + (self.phi.size if kind == "stairs" else 0)

    def params(self):
        parts = [self.theta.ravel(), self.beta] + ([self.phi] if self.kind == "stairs" else [])
        return np.concatenate(parts)

    def set_params(self, v):
        self.theta = v[: self.theta.size].reshape(self.V, 3).copy(); self.beta = v[self.theta.size: self.theta.size + 1].copy()
        if self.kind == "stairs":
            self.phi = v[self.theta.size + 1:].copy()

    def sentence_vector(self, ids):
        ids = ids[: self.L]; return sentence_bloch(self.kind, [self.theta[w] for w in ids], self.phi, len(ids))

    def circuit_probs(self, ids) -> np.ndarray:
        z = self.beta[0] * self.sentence_vector(ids); z = z - z.max(); e = np.exp(z); return e / e.sum()

    def predict_proba(self, X_ids):
        return np.array([self.circuit_probs(ids) for ids in X_ids])


def cross_entropy(P, y):
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))


def loss_and_grad(reader: Reader, ids, y: int):
    """Cross-entropy and its exact gradient w.r.t. the word angles present in the sentence, the combine angles
    (stairs) and beta: softmax chain rule on top of parameter-shift derivatives of the three expectation values."""
    ids = ids[: reader.L]; nw = len(ids); kind = reader.kind
    thetas = [reader.theta[w].copy() for w in ids]; phi = reader.phi.copy(); beta = reader.beta[0]
    N, D = sentence_moments(kind, thetas, phi, nw); b = N / D if D > 1e-14 else np.zeros(3)
    z = beta * b; z = z - z.max(); p = np.exp(z); p /= p.sum()
    loss = -np.log(p[y] + 1e-12)
    dL_dz = p.copy(); dL_dz[y] -= 1.0
    dL_db = beta * dL_dz; dL_dbeta = float(dL_dz @ b)
    def d_bloch(Np, Dp, Nm, Dm):
        dN = (Np - Nm) / 2.0; dD = (Dp - Dm) / 2.0            # shift-rule derivatives of numerator and norm
        return (dN * D - N * dD) / (D * D) if D > 1e-14 else np.zeros(3)
    grad_theta = {}; grad_phi = {}
    for t, w in enumerate(ids):
        g = np.zeros(3)
        for j in range(3):
            o = thetas[t][j]
            thetas[t][j] = o + np.pi / 2; Np, Dp = sentence_moments(kind, thetas, phi, nw)
            thetas[t][j] = o - np.pi / 2; Nm, Dm = sentence_moments(kind, thetas, phi, nw); thetas[t][j] = o
            g[j] = dL_db @ d_bloch(Np, Dp, Nm, Dm)
        grad_theta[w] = grad_theta.get(w, np.zeros(3)) + g
    if kind == "stairs":
        for t in range(1, nw):
            o = phi[t]
            phi[t] = o + np.pi / 2; Np, Dp = sentence_moments(kind, thetas, phi, nw)
            phi[t] = o - np.pi / 2; Nm, Dm = sentence_moments(kind, thetas, phi, nw); phi[t] = o
            grad_phi[t] = dL_db @ d_bloch(Np, Dp, Nm, Dm)
    return float(loss), grad_theta, grad_phi, dL_dbeta


def train_adam(reader: Reader, X_ids, y, rng: np.random.Generator, epochs: int = 20, batch: int = 32, lr: float = 0.05, l2: float = 1e-4, X_val=None, y_val=None):
    """Mini-batch Adam on parameter-shift gradients; returns the per-epoch trace and restores the best-validation parameters."""
    m_t = np.zeros_like(reader.theta); v_t = np.zeros_like(reader.theta); m_p = np.zeros_like(reader.phi); v_p = np.zeros_like(reader.phi); m_b = 0.0; v_b = 0.0
    step = 0; trace = []; best = (np.inf, reader.params().copy())
    for ep in range(epochs):
        idx = rng.permutation(len(X_ids)); ep_loss = []
        for b0 in range(0, len(idx), batch):
            bi = idx[b0:b0 + batch]; gT = np.zeros_like(reader.theta); gP = np.zeros_like(reader.phi); gB = 0.0; L = 0.0
            for i in bi:
                l, gt, gp, gb = loss_and_grad(reader, X_ids[i], int(y[i])); L += l; gB += gb / len(bi)
                for w, g in gt.items():
                    gT[w] += g / len(bi)
                for t, g in gp.items():
                    gP[t] += g / len(bi)
            gT += l2 * reader.theta; step += 1
            m_t = 0.9 * m_t + 0.1 * gT; v_t = 0.999 * v_t + 0.001 * gT ** 2
            reader.theta -= lr * (m_t / (1 - 0.9 ** step)) / (np.sqrt(v_t / (1 - 0.999 ** step)) + 1e-8)
            m_b = 0.9 * m_b + 0.1 * gB; v_b = 0.999 * v_b + 0.001 * gB ** 2
            reader.beta[0] -= lr * (m_b / (1 - 0.9 ** step)) / (np.sqrt(v_b / (1 - 0.999 ** step)) + 1e-8)
            if reader.kind == "stairs":
                m_p = 0.9 * m_p + 0.1 * gP; v_p = 0.999 * v_p + 0.001 * gP ** 2
                reader.phi -= lr * (m_p / (1 - 0.9 ** step)) / (np.sqrt(v_p / (1 - 0.999 ** step)) + 1e-8)
            ep_loss.append(L / len(bi))
        val = cross_entropy(reader.predict_proba(X_val), y_val) if X_val is not None else float(np.mean(ep_loss))
        trace.append({"epoch": ep, "train_loss": float(np.mean(ep_loss)), "val_loss": val})
        if val < best[0]:
            best = (val, reader.params().copy())
    reader.set_params(best[1]); return trace


def train_spsa(reader: Reader, X_ids, y, rng: np.random.Generator, steps: int = 400, batch: int = 64, a: float = 0.2, c: float = 0.1, alpha: float = 0.602, gamma: float = 0.101):
    theta = reader.params(); trace = []
    for k in range(steps):
        ak = a / (k + 1 + 0.1 * steps) ** alpha; ck = c / (k + 1) ** gamma
        idx = rng.choice(len(X_ids), min(batch, len(X_ids)), replace=False); Xb = [X_ids[i] for i in idx]; yb = y[idx]
        delta = rng.choice([-1.0, 1.0], size=theta.size)
        reader.set_params(theta + ck * delta); lp = cross_entropy(reader.predict_proba(Xb), yb)
        reader.set_params(theta - ck * delta); lm = cross_entropy(reader.predict_proba(Xb), yb)
        theta = theta - ak * (lp - lm) / (2 * ck) * delta; trace.append(0.5 * (lp + lm))
    reader.set_params(theta); return trace
