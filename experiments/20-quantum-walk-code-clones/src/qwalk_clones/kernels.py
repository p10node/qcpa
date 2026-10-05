"""Graph kernels for AST clone detection: three CTQW kernels + four classical baselines.

All kernels are implemented here from scratch (no GraKeL) so that every normalisation is explicit
and testable; ``tests/test_kernels.py`` checks each one against hand-computed values on tiny
graphs and against permutation invariance.

Every kernel returns a value in [0, 1] with ``k(G, G) = 1``:

===================  =========================================================================
``bag``              cosine similarity of node-type count vectors
``wl``               Weisfeiler-Lehman subtree kernel, h = 3 (Shervashidze et al., JMLR 2011)
``sp``               shortest-path kernel with labelled endpoints (Borgwardt & Kriegel, 2005)
``rw``               geometric random-walk kernel on the label-matched direct product graph,
                     lambda = 0.01 (Gaertner et al. 2003; Vishwanathan et al., JMLR 2010)
``ctqw_qjsd``        CTQW-QJSD on the composite graph, degree-weighted split-support states
``ctqw_qjsd_pm``     same composite, symmetric/antisymmetric states (Rossi et al., PRE 2015)
``ctqw_qjsd_lab``    ``ctqw_qjsd`` with an on-site potential ``lambda * u(node label)``
``ctqw_amm``         RBF kernel on an average-mixing-matrix fingerprint (Godsil 2013)
``ctqw_spec``        1 - JSD between the per-graph dephased CTQW spectra
===================  =========================================================================
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from . import ctqw
from .graphs import GraphData, LabelVocab

WL_H = 3
RW_LAMBDA = 0.01
RW_STEPS = 24
LAB_POTENTIAL = 1.0


def label_potentials(vocab: LabelVocab, strength: float = LAB_POTENTIAL) -> np.ndarray:
    """Deterministic on-site potential per AST node type, uniform-ish in [0, strength].

    A stable hash of the label string is used rather than the vocabulary index so that the
    potential does not encode an arbitrary ordinal relation between node types.
    """
    out = np.empty(len(vocab))
    for i, lab in enumerate(vocab.labels):
        h = hashlib.sha256(lab.encode()).digest()
        out[i] = strength * (int.from_bytes(h[:8], "big") / 2.0 ** 64)
    return out


# --------------------------------------------------------------------------- per-graph reps
@dataclass
class Rep:
    data: GraphData
    bag: dict[int, int] = field(default_factory=dict)
    wl: dict[int, int] = field(default_factory=dict)
    spf: dict[int, int] = field(default_factory=dict)
    amm: np.ndarray | None = None
    spec: np.ndarray | None = None
    self_k: dict[str, float] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.data.n


def _cosine_sparse(f1: dict[int, int], f2: dict[int, int]) -> float:
    if len(f1) > len(f2):
        f1, f2 = f2, f1
    dot = sum(v * f2.get(k, 0) for k, v in f1.items())
    n1 = np.sqrt(sum(v * v for v in f1.values()))
    n2 = np.sqrt(sum(v * v for v in f2.values()))
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


# ---- Weisfeiler-Lehman ------------------------------------------------------------
def wl_features(datas: list[GraphData], h: int = WL_H) -> list[dict[int, int]]:
    """WL subtree features with a *shared* label-compression table across the whole corpus."""
    adj = [[np.flatnonzero(d.A[i]) for i in range(d.n)] for d in datas]
    labels = [d.labels.copy() for d in datas]
    compress: dict[tuple, int] = {}
    feats: list[Counter] = [Counter() for _ in datas]
    for gi, lab in enumerate(labels):
        feats[gi].update(("0", int(x)) for x in lab)  # type: ignore[arg-type]
    for it in range(1, h + 1):
        new_labels = []
        for gi, d in enumerate(datas):
            cur = labels[gi]
            nxt = np.empty(d.n, dtype=np.int64)
            for i in range(d.n):
                key = (it, int(cur[i]), tuple(sorted(int(cur[j]) for j in adj[gi][i])))
                if key not in compress:
                    compress[key] = len(compress)
                nxt[i] = compress[key]
            new_labels.append(nxt)
            feats[gi].update((str(it), int(x)) for x in nxt)  # type: ignore[arg-type]
        labels = new_labels
    out = []
    keymap: dict[tuple, int] = {}
    for f in feats:
        d: dict[int, int] = {}
        for k, v in f.items():
            if k not in keymap:
                keymap[k] = len(keymap)
            d[keymap[k]] = v
        out.append(d)
    return out


def wl_kernel(r1: Rep, r2: Rep) -> float:
    return _cosine_sparse(r1.wl, r2.wl)


# ---- shortest path ----------------------------------------------------------------
def sp_features(d: GraphData, n_labels: int) -> dict[int, int]:
    """Counts of (label_u, label_v, dist) triples over unordered vertex pairs."""
    if d.n < 2:
        return {}
    D = shortest_path(sp.csr_matrix(d.A), method="D", unweighted=True, directed=False)
    iu, ju = np.triu_indices(d.n, 1)
    dist = D[iu, ju]
    ok = np.isfinite(dist)
    iu, ju, dist = iu[ok], ju[ok], dist[ok].astype(np.int64)
    la, lb = d.labels[iu], d.labels[ju]
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    key = (lo * n_labels + hi) * 512 + np.minimum(dist, 511)   # corpus-wide key for the triple
    uniq, cnt = np.unique(key, return_counts=True)
    return {int(k): int(v) for k, v in zip(uniq, cnt)}


def sp_kernel(r1: Rep, r2: Rep) -> float:
    return _cosine_sparse(r1.spf, r2.spf)


# ---- bag of node types ------------------------------------------------------------
def bag_features(d: GraphData) -> dict[int, int]:
    u, c = np.unique(d.labels, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}


def bag_kernel(r1: Rep, r2: Rep) -> float:
    return _cosine_sparse(r1.bag, r2.bag)


# ---- geometric random walk --------------------------------------------------------
def _rw_raw(d1: GraphData, d2: GraphData, lam: float = RW_LAMBDA, steps: int = RW_STEPS) -> float:
    """``sum_k lam^k q^T W_x^k q`` on the label-matched direct product graph."""
    n1, n2 = d1.n, d2.n
    match = (d1.labels[:, None] == d2.labels[None, :])
    q = match.ravel().astype(float)
    if q.sum() == 0:
        return 0.0
    e1 = np.vstack([d1.edges, d1.edges[:, ::-1]]) if len(d1.edges) else np.zeros((0, 2), np.int64)
    e2 = np.vstack([d2.edges, d2.edges[:, ::-1]]) if len(d2.edges) else np.zeros((0, 2), np.int64)
    total = float(q.sum())
    if len(e1) and len(e2):
        m = (d1.labels[e1[:, 0]][:, None] == d2.labels[e2[:, 0]][None, :]) & \
            (d1.labels[e1[:, 1]][:, None] == d2.labels[e2[:, 1]][None, :])
        i, j = np.nonzero(m)
        if len(i):
            src = e1[i, 0] * n2 + e2[j, 0]
            dst = e1[i, 1] * n2 + e2[j, 1]
            W = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n1 * n2, n1 * n2))
            v = q.copy()
            coef = 1.0
            for _ in range(steps):
                v = W @ v
                coef *= lam
                term = coef * float(q @ v)
                total += term
                if abs(term) < 1e-12 * max(total, 1.0):
                    break
    return total


def rw_kernel(r1: Rep, r2: Rep) -> float:
    k12 = _rw_raw(r1.data, r2.data)
    k11 = r1.self_k["rw"]
    k22 = r2.self_k["rw"]
    den = np.sqrt(max(k11, 1e-300) * max(k22, 1e-300))
    return float(np.clip(k12 / den, 0.0, 1.0)) if den > 0 else 0.0


# ---- CTQW: composite QJSD ---------------------------------------------------------
def _qjsd_raw(d1: GraphData, d2: GraphData, pot: np.ndarray | None, bridge: str) -> tuple[float, float]:
    p1 = None if pot is None else pot[d1.labels]
    p2 = None if pot is None else pot[d2.labels]
    q_split, q_pm = ctqw.qjsd_composite(d1.A, d2.A, p1, p2, bridge=bridge)
    # split states: similar graphs -> the two dephased walks look alike -> small divergence -> k = 1 - QJSD.
    # +/- states (Rossi, Torsello, Hancock 2015): for isomorphic graphs psi+ and psi- dephase to
    # orthogonal states and the divergence is MAXIMAL (1 bit), so the kernel is the divergence itself.
    return 1.0 - q_split, q_pm


def qjsd_kernels(r1: Rep, r2: Rep, pot: np.ndarray | None = None, bridge: str = "complete",
                 tag: str = "qjsd") -> tuple[float, float]:
    """Cosine-normalised ``(k_split, k_pm)``; the self-kernels use G paired with a copy of G."""
    k12s, k12p = _qjsd_raw(r1.data, r2.data, pot, bridge)
    s1, p1 = r1.self_k[tag + "_s"], r1.self_k[tag + "_p"]
    s2, p2 = r2.self_k[tag + "_s"], r2.self_k[tag + "_p"]
    ks = k12s / np.sqrt(max(s1, 1e-12) * max(s2, 1e-12))
    kp = k12p / np.sqrt(max(p1, 1e-12) * max(p2, 1e-12))
    return float(np.clip(ks, 0.0, 1.0)), float(np.clip(kp, 0.0, 1.0))


# ---- CTQW: average mixing matrix fingerprint --------------------------------------
_AMM_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
AMM_TOP_EIGS = 10


def amm_fingerprint(d: GraphData, pot: np.ndarray | None = None) -> np.ndarray:
    """Permutation-invariant fingerprint of the average mixing matrix.

    Deliberately *scale-free*: return probabilities are multiplied by n and row entropies divided
    by log2(n), so the fingerprint does not simply encode the number of AST nodes (see README
    section 5.4 on the size confound).
    """
    H = ctqw.hamiltonian(d.A, None if pot is None else pot[d.labels])
    w, V, groups = ctqw.eig_groups(H)
    M = ctqw.amm_from_eig(V, groups)
    diag = np.diag(M)
    rows = np.clip(M, 1e-15, None)
    row_ent = -(rows * np.log2(rows)).sum(1) / np.log2(max(d.n, 2))
    eigs = np.sort(np.clip(np.linalg.eigvalsh((M + M.T) / 2.0), 0, None))[::-1]
    eigs = np.pad(eigs[:AMM_TOP_EIGS], (0, max(0, AMM_TOP_EIGS - len(eigs))))
    dq = np.quantile(diag * d.n, _AMM_QUANTILES)
    eq = np.quantile(row_ent, _AMM_QUANTILES)
    spread = float(w[-1] - w[0])
    return np.concatenate([
        dq, [float(np.mean(diag) * d.n), float(np.std(diag) * d.n)],
        eq, [float(np.mean(row_ent)), float(np.std(row_ent))],
        eigs,
        [len(groups) / d.n,
         float(w[-1] - w[-2]) / spread if d.n > 1 and spread > 0 else 0.0,
         float(np.mean(d.degrees)), float(np.std(d.degrees) / max(np.mean(d.degrees), 1e-9))],
    ])


@dataclass
class AmmScaler:
    """z-scoring + RBF bandwidth, both fitted on the *training* graphs only."""

    mean: np.ndarray
    std: np.ndarray
    gamma: float

    def transform(self, f: np.ndarray) -> np.ndarray:
        return (f - self.mean) / self.std


def fit_amm_scaler(feats: list[np.ndarray], seed: int = 0) -> AmmScaler:
    X = np.asarray(feats, float)
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-9] = 1.0
    Z = (X - mean) / std
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(Z), size=(min(4000, len(Z) * 4), 2))
    d2 = ((Z[idx[:, 0]] - Z[idx[:, 1]]) ** 2).sum(1)
    med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
    return AmmScaler(mean, std, 1.0 / med)


def amm_kernel(r1: Rep, r2: Rep, scaler: AmmScaler) -> float:
    z1, z2 = scaler.transform(r1.amm), scaler.transform(r2.amm)
    return float(np.exp(-scaler.gamma * float(((z1 - z2) ** 2).sum())))


# ---- CTQW: per-graph dephased spectrum --------------------------------------------
def spec_fingerprint(d: GraphData) -> np.ndarray:
    H = ctqw.hamiltonian(d.A)
    psi = ctqw.degree_state(d.degrees, d.n, 0)
    return ctqw.dephased_spectrum(H, psi)


def spec_kernel(r1: Rep, r2: Rep) -> float:
    return float(np.clip(1.0 - ctqw.jsd_spectra(r1.spec, r2.spec), 0.0, 1.0))


# --------------------------------------------------------------------------- driver
def build_reps(datas: list[GraphData], vocab: LabelVocab, need: set[str]) -> dict[str, Rep]:
    """Compute every per-graph representation required by the kernels in ``need``."""
    reps = {d.fid: Rep(d) for d in datas}
    n_labels = max(len(vocab), 1)
    if {"bag"} & need:
        for d in datas:
            reps[d.fid].bag = bag_features(d)
    if {"wl"} & need:
        for d, f in zip(datas, wl_features(datas, WL_H)):
            reps[d.fid].wl = f
    if {"sp"} & need:
        for d in datas:
            reps[d.fid].spf = sp_features(d, n_labels)
    if {"rw"} & need:
        for d in datas:
            reps[d.fid].self_k["rw"] = _rw_raw(d, d)
    if {"ctqw_spec"} & need:
        for d in datas:
            reps[d.fid].spec = spec_fingerprint(d)
    if {"ctqw_amm"} & need:
        for d in datas:
            reps[d.fid].amm = amm_fingerprint(d)
    for tag, pot in (("qjsd", None), ("qjsd_lab", label_potentials(vocab))):
        if tag == "qjsd" and not ({"ctqw_qjsd", "ctqw_qjsd_pm"} & need):
            continue
        if tag == "qjsd_lab" and "ctqw_qjsd_lab" not in need:
            continue
        for d in datas:
            s, p = _qjsd_raw(d, d, pot, "complete")
            reps[d.fid].self_k[tag + "_s"] = s
            reps[d.fid].self_k[tag + "_p"] = p
    return reps
