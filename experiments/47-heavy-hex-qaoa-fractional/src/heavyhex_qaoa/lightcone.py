"""Exact QAOA energies of the Ising spin glass H = Σ_(ij)∈E J_ij Z_i Z_j at any n, by light cones.

Convention (experiment 01's, so its 3-regular angles transfer unchanged):
    |γ, β⟩ = Π_k U_B(β_k) U_C(γ_k) |+⟩^n,   U_C(γ) = Π_e RZZ(−γ J_e) = exp(+iγ H / 2),   U_B(β) = Π_q RX(2β_q)
and the objective is to MINIMISE ⟨H⟩. For J ≡ +1 this is MaxCut with C = Σ (1 − Z Z)/2 and U_C = exp(−iγC).

⟨Z_u Z_v⟩ after p layers depends only on the qubits within graph distance p of {u, v} (reverse light cone), so the
energy is a sum of small statevector simulations: ≤ 6 qubits at p = 1, ≤ 10 at p = 2, ≤ 16 at p = 3 on heavy-hex
(heavy-hex's shortest cycle has length 12, so every cone with p ≤ 4 is a tree). At p = 1 on a triangle-free graph
there is a closed form (Wang, Hadfield, Jiang, Rieffel PRA 97, 022304 (2018), weighted here):
    ⟨Z_u Z_v⟩ = −½ sin 4β · sin(γ J_uv) · [Π_{w∈N(u)\\v} cos(γ J_uw) + Π_{w∈N(v)\\u} cos(γ J_vw)].
Gauge symmetry: X_w commutes with U_B and |+⟩ and flips the signs of the J's at w, so on a tree cone every edge's
J_e ⟨Z Z⟩_e equals that of the all-|J| (unfrustrated) instance — at p ≤ 4 the QAOA energy of a ±J instance on
heavy-hex is exactly the MaxCut energy of the same graph and cannot see the frustrated hexagons.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- p = 1 closed form
def zz_p1(n: int, edges, J, gamma: float, beta: float) -> np.ndarray:
    """Closed-form ⟨Z_u Z_v⟩ per edge at p = 1 (triangle-free graphs only; heavy-hex qualifies)."""
    J = np.asarray(J, float)
    nb: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), j in zip(edges, J):
        nb[a].append((b, j))
        nb[b].append((a, j))
    out = np.empty(len(edges))
    s4b = math.sin(4 * beta)
    for k, ((u, v), j) in enumerate(zip(edges, J)):
        pu = math.prod(math.cos(gamma * jw) for w, jw in nb[u] if w != v)
        pv = math.prod(math.cos(gamma * jw) for w, jw in nb[v] if w != u)
        out[k] = -0.5 * s4b * math.sin(gamma * j) * (pu + pv)
    return out


def energy_p1(n, edges, J, gamma, beta) -> float:
    return float(np.dot(J, zz_p1(n, edges, J, gamma, beta)))


def is_triangle_free(n, edges) -> bool:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    return sum(nx.triangles(g).values()) == 0


# ----------------------------------------------------------------------------- statevector light cones
def _apply_mixer(psi: np.ndarray, k: int, beta: float) -> np.ndarray:
    """exp(−iβ Σ X) on k qubits (big-endian vector reshaped to (2,)*k)."""
    c, s = math.cos(beta), -1j * math.sin(beta)
    psi = psi.reshape((2,) * k)
    for q in range(k):
        a = np.take(psi, 0, axis=q)
        b = np.take(psi, 1, axis=q)
        psi = np.stack([c * a + s * b, s * a + c * b], axis=q)
    return psi.reshape(-1)


def _zvals(k: int) -> np.ndarray:
    """z[q, x] = ±1 for basis index x (big-endian: qubit 0 is the most significant bit)."""
    x = np.arange(2 ** k)
    return np.array([1 - 2 * ((x >> (k - 1 - q)) & 1) for q in range(k)], dtype=np.int8)


def statevector(n: int, edges, J, gammas, betas) -> np.ndarray:
    """Full QAOA statevector (big-endian), for tests and n ≤ ~22."""
    z = _zvals(n)
    D = np.zeros(2 ** n)
    for (a, b), j in zip(edges, J):
        D += j * (z[a] * z[b])
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(0.5j * g * D)
        psi = _apply_mixer(psi, n, b)
    return psi


def diag_energies(n: int, edges, J) -> np.ndarray:
    z = _zvals(n)
    D = np.zeros(2 ** n)
    for (a, b), j in zip(edges, J):
        D += j * (z[a] * z[b])
    return D


@dataclass
class Cone:
    k: int                       # qubits in the cone
    u: int                       # local index of the edge's endpoints
    v: int
    D: np.ndarray                # diagonal Σ J z z on the cone (length 2^k)
    zz: np.ndarray               # z_u z_v per basis state


class LightCones:
    """Pre-computed radius-p cones of every edge; energy(γ, β) sums the cone statevectors.
    Identical weighted cones are simulated once (canonical key = sorted local edge list after BFS relabelling)."""

    def __init__(self, n: int, edges, J, p: int, max_qubits: int = 22):
        self.n, self.edges, self.J, self.p = n, [tuple(e) for e in edges], np.asarray(J, float), p
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for (a, b), j in zip(self.edges, self.J):
            g.add_edge(a, b, J=float(j))
        self.cones: list[Cone] = []
        self.index: list[int] = []
        keys: dict = {}
        self.sizes = []
        for (a, b) in self.edges:
            dist = nx.multi_source_dijkstra_path_length(g, {a, b}, cutoff=p)
            nodes = sorted(dist, key=lambda x: (dist[x], x))
            # canonical-ish relabelling: BFS from the edge, ties by J pattern is not needed for correctness
            loc = {x: i for i, x in enumerate([a, b] + [x for x in nodes if x not in (a, b)])}
            k = len(loc)
            self.sizes.append(k)
            if k > max_qubits:
                raise ValueError(f"light cone of edge {(a, b)} at p = {p} has {k} qubits > {max_qubits}")
            sub = [(min(loc[x], loc[y]), max(loc[x], loc[y]), round(d["J"], 12))
                   for x, y, d in g.subgraph(loc).edges(data=True)]
            key = (k, tuple(sorted(sub)))
            if key not in keys:
                z = _zvals(k)
                D = np.zeros(2 ** k)
                for x, y, j in sub:
                    D += j * (z[x] * z[y])
                keys[key] = len(self.cones)
                self.cones.append(Cone(k, 0, 1, D, (z[0] * z[1]).astype(float)))
            self.index.append(keys[key])
        self.index = np.asarray(self.index)
        self.mult = np.bincount(self.index, minlength=len(self.cones))

    @property
    def max_cone(self) -> int:
        return max(self.sizes)

    def cone_zz(self, gammas, betas) -> np.ndarray:
        out = np.empty(len(self.cones))
        for i, c in enumerate(self.cones):
            psi = np.full(2 ** c.k, 2 ** (-c.k / 2), dtype=complex)
            for g, b in zip(gammas, betas):
                psi = psi * np.exp(0.5j * g * c.D)
                psi = _apply_mixer(psi, c.k, b)
            out[i] = float(np.dot(np.abs(psi) ** 2, c.zz))
        return out

    def zz(self, gammas, betas) -> np.ndarray:
        """⟨Z_u Z_v⟩ per edge (edges order)."""
        return self.cone_zz(gammas, betas)[self.index]

    def energy(self, gammas, betas) -> float:
        return float(np.dot(self.J, self.zz(gammas, betas)))


def energy(n, edges, J, gammas, betas, cones: LightCones | None = None) -> float:
    p = len(gammas)
    if p == 1 and cones is None:
        return energy_p1(n, edges, J, gammas[0], betas[0])
    cones = cones or LightCones(n, edges, J, p)
    return cones.energy(gammas, betas)


# ----------------------------------------------------------------------------- angle optimisation
def optimise_p1(n, edges, J, grid: int = 41) -> dict:
    """Global optimum of the p = 1 closed form: grid over γ ∈ (0, π), β ∈ (0, π/2), then L-BFGS-B polish."""
    f = lambda x: energy_p1(n, edges, J, x[0], x[1])
    gs = np.linspace(0.02, math.pi - 0.02, grid)
    bs = np.linspace(0.02, math.pi / 2 - 0.02, grid)
    vals = np.array([[f((g, b)) for b in bs] for g in gs])
    i, j = np.unravel_index(np.argmin(vals), vals.shape)
    r = minimize(f, x0=[gs[i], bs[j]], method="L-BFGS-B", bounds=[(0, math.pi), (0, math.pi / 2)])
    return {"gammas": [float(r.x[0])], "betas": [float(r.x[1])], "energy": float(r.fun), "nfev": int(r.nfev) + grid * grid}


def interp(x: np.ndarray) -> np.ndarray:
    """INTERP initialisation p → p+1 (Zhou, Wang, Choi, Pichler, Lukin, PRX 10, 021067 (2020))."""
    p = len(x)
    out = np.zeros(p + 1)
    for i in range(p + 1):
        a = x[i - 1] if i >= 1 else 0.0
        b = x[i] if i < p else 0.0
        out[i] = (i / p) * a + ((p - i) / p) * b
    return out


def optimise(n, edges, J, p: int, start: dict, cones: LightCones | None = None, extra_starts: int = 2,
             seed: int = 0, maxiter: int = 400) -> dict:
    """Local optimisation (L-BFGS-B, finite differences) of the exact light-cone energy at depth p, from INTERP of the
    depth-(p−1) optimum plus `extra_starts` seeded perturbations; returns the best."""
    cones = cones or LightCones(n, edges, J, p)
    f = lambda x: cones.energy(x[:p], x[p:])
    x0 = np.concatenate([interp(np.asarray(start["gammas"])), interp(np.asarray(start["betas"]))])
    rng = np.random.default_rng(seed)
    starts = [x0] + [x0 + rng.normal(0, 0.1, size=x0.shape) for _ in range(extra_starts)]
    best, nfev = None, 0
    for s in starts:
        r = minimize(f, x0=s, method="L-BFGS-B", options={"maxiter": maxiter})
        nfev += int(r.nfev)
        if best is None or r.fun < best.fun:
            best = r
    return {"gammas": [float(v) for v in best.x[:p]], "betas": [float(v) for v in best.x[p:]], "energy": float(best.fun),
            "nfev": nfev, "max_cone_qubits": cones.max_cone, "distinct_cones": len(cones.cones)}
