"""Factoring N = p * q as a QUBO.

Multiplication-table (column) form (Burges 2002; Schaller & Schuetzhold 2010; Jiang et al. 2018):
    E_j = sum_{i+k=j} p_i q_k + sum_{carries into j} c - N_j - sum_{m=1..M_j} 2^m c_{j,j+m} = 0,   j = 0 .. bp+bq-1,
where the carry bit c_{j,j+m} is bit (m-1) of the carry out of column j and lands in column j+m. M_j is the
column-wise tight carry count (bit length of the largest possible carry). Carries telescope:
sum_j 2^j E_j = p q - N identically, so all E_j = 0 <=> p q = N.

Preprocessing (a rule engine on the equations, in the spirit of Burges 2002, Xu et al. 2012, Dattani & Bryans 2014;
no knowledge of the answer is used):
  * fixed bits: p_0 = q_0 = 1 (odd), p_{bp-1} = q_{bq-1} = 1 (the factor bit lengths are given, as in the literature);
  * bounds: a monomial whose value 0 (or 1) would put the equation outside the range of the remaining terms is fixed;
  * parity: an equation mod 2 with one odd monomial fixes it, with two odd single variables gives y = x or y = 1 - x;
  * truth tables: equations on <= 6 variables are enumerated; constant variables are fixed, (anti-)equal pairs merged;
  * a monomial forced to 0 with >= 2 variables becomes a derived constraint used only for further propagation.
Substitutions are affine in one variable (x := a, x := y, x := 1 - y), so degrees never grow; carries and aux variables
are always eliminated in favour of p / q bits.

Blocks: column equations are merged into blocks of b columns, E_B = sum_{j in B} 2^{j-j0} E_j; carries internal to a
block cancel (b = 1: column form; b = None: one block = the direct form (N - p q)^2).

Quadratisation: every degree-2 monomial uv in a block equation is replaced by an aux bit w with the Rosenberg penalty
lam_w (3w + uv - 2uw - 2vw) >= 0 (= 0 iff w = uv). H = sum_B E_B^2 + sum_w lam_w R(u, v, w) >= 0, H = 0 exactly on valid
factorisations, for any lam_w > 0.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from math import gcd
from functools import reduce
import itertools
import numpy as np

from qcore.qubo import QUBO
from .data import Semiprime, bitlen

ONE = frozenset()
RANK = {"p": 0, "q": 0, "c": 1, "d": 1, "w": 2}


# ----------------------------------------------------------------------------- multilinear integer polynomials
def padd(poly: dict, mono, a: int):
    if a:
        v = poly.get(mono, 0) + a
        if v:
            poly[mono] = v
        else:
            poly.pop(mono, None)


def pcombine(*terms):
    """sum of scale * poly for (scale, poly) pairs."""
    out: dict = {}
    for s, p in terms:
        for m, a in p.items():
            padd(out, m, s * a)
    return out


def psubst(poly: dict, v: int, c0: int, s: int, y: int | None) -> dict:
    """Substitute v := c0 + s*y (multilinear: y*y = y)."""
    if not any(v in m for m in poly):
        return poly
    out: dict = {}
    for m, a in poly.items():
        if v not in m:
            padd(out, m, a); continue
        rest = m - {v}
        if c0:
            padd(out, rest, a * c0)
        if s:
            padd(out, rest | {y}, a * s)
    return out


def pvars(poly: dict) -> set:
    return set().union(*poly.keys()) if poly else set()


def peval(poly: dict, val) -> int:
    return sum(a * all(val[v] for v in m) for m, a in poly.items())


# ----------------------------------------------------------------------------- the system
@dataclass
class System:
    sp: Semiprime
    names: list = field(default_factory=list)
    kinds: list = field(default_factory=list)
    cols: dict = field(default_factory=dict)          # column j -> poly
    derived: list = field(default_factory=list)       # extra constraints (propagation only)
    subst: dict = field(default_factory=dict)         # var -> (c0, s, y): var = c0 + s*y
    stats: dict = field(default_factory=dict)
    P: list = field(default_factory=list)
    Q: list = field(default_factory=list)

    def var(self, name: str, kind: str) -> int:
        self.names.append(name); self.kinds.append(kind)
        return len(self.names) - 1

    # ---------------------------------------------------------------- substitutions
    def resolve(self, v: int):
        """(c0, s, y) with v = c0 + s*y and y a live variable (or s = 0)."""
        if v not in self.subst:
            return 0, 1, v
        return self.subst[v]

    def assign(self, v: int, c0: int, s: int, y: int | None):
        """Record v := c0 + s*y (y live), substitute it everywhere."""
        assert v not in self.subst
        if s and y == v:
            raise ValueError("self substitution")
        for u, (a0, a1, uy) in list(self.subst.items()):
            if uy == v and a1:
                self.subst[u] = (a0 + a1 * c0, a1 * s, y if s else None)
        self.subst[v] = (c0, s, y if s else None)
        self.cols = {j: psubst(p, v, c0, s, y) for j, p in self.cols.items()}
        self.derived = [psubst(p, v, c0, s, y) for p in self.derived]

    def fix(self, v: int, val: int):
        self.assign(v, int(val), 0, None)

    def live_vars(self) -> set:
        return set().union(*(pvars(p) for p in self.cols.values())) if self.cols else set()

    def value_of(self, v: int, x: dict) -> int:
        c0, s, y = self.resolve(v)
        return c0 + (s * x[y] if s else 0)


def column_system(sp: Semiprime) -> System:
    """Column equations with column-wise tight carry counts; no bits fixed yet."""
    S = System(sp)
    bp, bq = sp.bp, sp.bq
    S.P = [S.var(f"p{i}", "p") for i in range(bp)]
    S.Q = [S.var(f"q{k}", "q") for k in range(bq)]
    J = bp + bq - 1
    Nb = [(sp.N >> j) & 1 for j in range(J + 1)]
    incoming = [[] for _ in range(J + 1)]
    ncarry = 0
    for j in range(J + 1):
        poly: dict = {}
        terms = [(S.P[i], S.Q[j - i]) for i in range(bp) if 0 <= j - i < bq]
        for a, b in terms:
            padd(poly, frozenset((a, b)), 1)
        for c in incoming[j]:
            padd(poly, frozenset((c,)), 1)
        padd(poly, ONE, -Nb[j])
        max_c = max(0, (len(terms) + len(incoming[j]) - Nb[j]) // 2)
        M = min(bitlen(max_c), J - j)
        for m in range(1, M + 1):
            c = S.var(f"c{j}_{j + m}", "c"); ncarry += 1
            padd(poly, frozenset((c,)), -(1 << m))
            incoming[j + m].append(c)
        S.cols[j] = poly
    S.stats["carries_tight"] = ncarry
    return S


def fix_known_bits(S: System):
    """p, q odd; MSBs set (bit lengths of the factors are given)."""
    for v in {S.P[0], S.Q[0], S.P[-1], S.Q[-1]}:
        if v not in S.subst:
            S.fix(v, 1)


# ----------------------------------------------------------------------------- rule engine
class Contradiction(Exception):
    pass


def _normalise(poly: dict) -> dict:
    if not poly:
        return poly
    g = reduce(gcd, (abs(a) for a in poly.values()))
    if len(poly) == 1 and ONE in poly:
        raise Contradiction("nonzero constant")
    gnc = reduce(gcd, (abs(a) for m, a in poly.items() if m != ONE))
    if poly.get(ONE, 0) % gnc:
        raise Contradiction("constant not divisible")
    if g > 1:
        return {m: a // g for m, a in poly.items()}
    return poly


def _bound_actions(poly: dict):
    """Monomials whose value is forced by the range of the other terms (monomials treated as independent)."""
    c = poly.get(ONE, 0)
    pos = sum(a for m, a in poly.items() if m != ONE and a > 0)
    neg = sum(a for m, a in poly.items() if m != ONE and a < 0)
    if c + neg > 0 or c + pos < 0:
        raise Contradiction("range")
    out = []
    for m, a in poly.items():
        if m == ONE:
            continue
        rmin = c + neg - min(a, 0); rmax = c + pos - max(a, 0)
        ok0 = rmin <= 0 <= rmax; ok1 = rmin <= -a <= rmax
        if not ok0 and not ok1:
            raise Contradiction("monomial")
        if ok0 != ok1:
            out.append(("mono", m, int(ok1)))
    return out


def _parity_actions(poly: dict):
    c = poly.get(ONE, 0)
    odd = [m for m, a in poly.items() if m != ONE and a % 2]
    if not odd:
        if c % 2:
            raise Contradiction("parity")
        return []
    if len(odd) == 1:
        return [("mono", odd[0], c % 2)]
    if len(odd) == 2 and len(odd[0]) == 1 and len(odd[1]) == 1:
        (x,), (y,) = tuple(odd[0]), tuple(odd[1])
        return [("rel", x, y, c % 2)]          # x + y = c (mod 2): y = x (c even) or y = 1 - x
    return []


def _table_actions(poly: dict, max_vars: int = 6):
    vs = sorted(pvars(poly))
    if not vs or len(vs) > max_vars:
        return []
    idx = {v: i for i, v in enumerate(vs)}
    A = np.array(list(itertools.product([0, 1], repeat=len(vs))), dtype=np.int64)
    val = np.zeros(len(A), dtype=np.int64)
    for m, a in poly.items():
        val += a * (np.all(A[:, [idx[v] for v in m]], axis=1) if m else 1)
    sat = A[val == 0]
    if len(sat) == 0:
        raise Contradiction("table")
    out = []
    for v in vs:
        col = sat[:, idx[v]]
        if np.all(col == col[0]):
            out.append(("fix", v, int(col[0])))
    if out:
        return out
    for x, y in itertools.combinations(vs, 2):
        cx, cy = sat[:, idx[x]], sat[:, idx[y]]
        if np.all(cx == cy):
            out.append(("rel", x, y, 0))
        elif np.all(cx == 1 - cy):
            out.append(("rel", x, y, 1))
    return out


def _apply(S: System, act) -> bool:
    kind = act[0]
    if kind == "fix":
        _, v, val = act
        if v in S.subst:
            return False
        S.fix(v, val); return True
    if kind == "mono":
        _, m, val = act
        if val == 1:
            for v in m:
                S.fix(v, 1)
            return True
        if len(m) == 1:
            (v,) = tuple(m); S.fix(v, 0); return True
        d = {m: 1}
        if d not in S.derived:
            S.derived.append(d); return True
        return False
    if kind == "rel":
        _, x, y, neg = act
        # eliminate the variable of higher rank (carries / aux before p, q), ties: larger index
        a, b = (x, y) if (RANK[S.kinds[x]], x) > (RANK[S.kinds[y]], y) else (y, x)
        if neg:
            S.assign(a, 1, -1, b)
        else:
            S.assign(a, 0, 1, b)
        return True
    raise ValueError(kind)


def simplify(S: System, max_table_vars: int = 6) -> System:
    counts = {"fix": 0, "rel": 0, "derived": 0, "rounds": 0}
    while True:
        counts["rounds"] += 1
        progressed = False
        for key in list(S.cols) + [("d", i) for i in range(len(S.derived))]:
            poly = S.cols[key] if not isinstance(key, tuple) else S.derived[key[1]]
            if not poly:
                continue
            poly = _normalise(poly)        # for rule detection only: column weights must stay intact for blocks
            acts = _bound_actions(poly) or _parity_actions(poly) or _table_actions(poly, max_table_vars)
            for act in acts:
                n_sub = len(S.subst)
                if _apply(S, act):
                    counts["rel" if act[0] == "rel" else ("fix" if len(S.subst) > n_sub else "derived")] += 1
                    progressed = True
                    break
            if progressed:
                break
        if not progressed:
            break
    S.derived = [d for d in S.derived if d]
    S.stats.update({f"rule_{k}": v for k, v in counts.items()})
    return S


# ----------------------------------------------------------------------------- QUBO construction
@dataclass
class Encoding:
    sp: Semiprime
    system: System
    qubo: QUBO
    var_ids: list            # QUBO index -> system var id
    kinds: list              # QUBO index -> kind
    blocks: list             # list of block polys (linear in QUBO vars after aux substitution)
    aux: dict                # frozenset(u, v) -> aux system id
    lam: float
    block: int | None
    elim: bool
    info: dict

    @property
    def n_vars(self) -> int:
        return self.qubo.n

    def decode(self, X: np.ndarray):
        """p, q integer arrays for samples X (R, n) or (n,)."""
        X = np.atleast_2d(np.asarray(X))
        pos = {v: i for i, v in enumerate(self.var_ids)}
        def bits(vs):
            out = np.zeros(len(X), dtype=np.int64)
            for i, v in enumerate(vs):
                c0, s, y = self.system.resolve(v)
                b = np.full(len(X), c0, dtype=np.int64)
                if s:
                    b = b + s * X[:, pos[y]].astype(np.int64)
                out += b << i
            return out
        return bits(self.system.P), bits(self.system.Q)

    def success(self, X: np.ndarray) -> np.ndarray:
        p, q = self.decode(X)
        return (p * q) == self.sp.N

    def planted(self) -> np.ndarray:
        """The planted factorisation (p < q) as a QUBO bitstring."""
        return self.assignment_for(self.sp.p, self.sp.q)

    def full_values(self, p: int, q: int) -> dict:
        """Values of every system variable for the factor pair (p, q): bits, long-multiplication carries,
        symmetry slack d = (q - p)/2 bits, aux = products."""
        S = self.system
        val = {}
        for i, v in enumerate(S.P):
            val[v] = (p >> i) & 1
        for k, v in enumerate(S.Q):
            val[v] = (q >> k) & 1
        incoming = {}
        for j in sorted(S.cols):
            colsum = sum(((p >> i) & 1) * ((q >> (j - i)) & 1) for i in range(self.sp.bp) if 0 <= j - i < self.sp.bq)
            colsum += incoming.get(j, 0)
            carry = (colsum - ((self.sp.N >> j) & 1)) // 2
            for v, nm in enumerate(S.names):
                if S.kinds[v] == "c" and nm.startswith(f"c{j}_"):
                    m = int(nm.split("_")[1]) - j
                    b = (carry >> (m - 1)) & 1
                    val[v] = b
                    incoming[j + m] = incoming.get(j + m, 0) + b
        for v, nm in enumerate(S.names):
            if S.kinds[v] == "d":
                val[v] = (((q - p) // 2) >> int(nm[1:])) & 1
        for w, (u, v) in self.aux_pair.items():
            val[w] = val[u] * val[v]
        return val

    def assignment_for(self, p: int, q: int) -> np.ndarray:
        val = self.full_values(p, q)
        return np.array([val[v] for v in self.var_ids], dtype=np.int64)


def build(sp: Semiprime, elim: bool = True, block: int | None = 1, lam: float = 1.0,
          sym_break: bool = False, max_table_vars: int = 6) -> Encoding:
    S = column_system(sp)
    fix_known_bits(S)
    if elim:
        simplify(S, max_table_vars)
    J = max(S.cols)
    groups = {}
    for j, poly in S.cols.items():
        key = 0 if block is None else j // block
        j0 = 0 if block is None else key * block
        groups.setdefault(key, []).append((1 << (j - j0), poly))
    blocks = []
    for key in sorted(groups):
        poly = pcombine(*groups[key])
        if poly:
            blocks.append(_normalise(poly))
    if sym_break and sp.bp == sp.bq:
        # p <= q:  q - p - 2 * sum_b 2^b d_b = 0, d in [0, 2^(bq-2))  (q - p even, < 2^(bq-1))
        poly: dict = {}
        for k, v in enumerate(S.Q):
            c0, s, y = S.resolve(v)
            padd(poly, ONE, (1 << k) * c0)
            if s:
                padd(poly, frozenset((y,)), (1 << k) * s)
        for i, v in enumerate(S.P):
            c0, s, y = S.resolve(v)
            padd(poly, ONE, -(1 << i) * c0)
            if s:
                padd(poly, frozenset((y,)), -(1 << i) * s)
        for b in range(max(0, sp.bq - 2)):
            d = S.var(f"d{b}", "d")
            padd(poly, frozenset((d,)), -(2 << b))
        if poly:
            blocks.append(_normalise(poly))
    # aux for every degree-2 monomial
    aux, aux_pair, aux_w = {}, {}, {}
    lin_blocks = []
    for poly in blocks:
        lp: dict = {}
        for m, a in poly.items():
            if len(m) == 2:
                if m not in aux:
                    u, v = sorted(m)
                    w = S.var(f"w[{S.names[u]}*{S.names[v]}]", "w")
                    aux[m] = w; aux_pair[w] = (u, v); aux_w[w] = 0
                w = aux[m]
                aux_w[w] = max(aux_w[w], abs(a))
                padd(lp, frozenset((w,)), a)
            elif len(m) > 2:
                raise ValueError("degree > 2 monomial")
            else:
                padd(lp, m, a)
        lin_blocks.append(lp)
    live = set().union(*(pvars(p) for p in lin_blocks)) if lin_blocks else set()
    live |= {S.resolve(v)[2] for v in S.P + S.Q if S.resolve(v)[1]}
    live |= {u for pair in aux_pair.values() for u in pair}
    order = sorted(live, key=lambda v: ("pqcdw".index(S.kinds[v]), v))
    pos = {v: i for i, v in enumerate(order)}
    n = len(order)
    Q = np.zeros((n, n)); off = 0.0
    for lp in lin_blocks:
        c0 = lp.get(ONE, 0)
        items = [(pos[next(iter(m))], a) for m, a in lp.items() if m != ONE]
        off += c0 * c0
        for i, a in items:
            Q[i, i] += a * a + 2 * c0 * a
        for (i, a), (k, b) in itertools.combinations(items, 2):
            r, c = min(i, k), max(i, k)
            Q[r, c] += 2 * a * b
    for w, (u, v) in aux_pair.items():
        L = lam * aux_w[w]
        iw, iu, iv = pos[w], pos[u], pos[v]
        Q[iw, iw] += 3 * L
        Q[min(iu, iv), max(iu, iv)] += L
        Q[min(iu, iw), max(iu, iw)] -= 2 * L
        Q[min(iv, iw), max(iv, iw)] -= 2 * L
    enc = Encoding(sp, S, QUBO(Q, off, [S.names[v] for v in order]), order, [S.kinds[v] for v in order],
                   lin_blocks, aux, lam, block, elim, {})
    enc.pos = pos; enc.aux_pair = aux_pair
    kinds = enc.kinds
    free_pq = [v for v in S.P + S.Q if v not in S.subst]
    enc.info = {
        "n_vars": n, "n_pq": sum(k in "pq" for k in kinds), "n_carry": sum(k == "c" for k in kinds),
        "n_aux": sum(k == "w" for k in kinds), "n_slack": sum(k == "d" for k in kinds),
        "free_pq": len(free_pq), "free_p": sum(v not in S.subst for v in S.P), "free_q": sum(v not in S.subst for v in S.Q),
        "n_blocks": len(lin_blocks), "carries_tight": S.stats.get("carries_tight"),
        "rules": {k: v for k, v in S.stats.items() if k.startswith("rule_")}, "derived": len(S.derived),
        "solved_by_preprocessing": len(free_pq) == 0,
    }
    enc.info.update(coefficient_stats(Q))
    return enc


def coefficient_stats(Q: np.ndarray) -> dict:
    """Largest / smallest |coefficient| of the QUBO and of its Ising form (h, J) -- the precision an annealer needs."""
    Q = np.asarray(Q, float)
    pair = np.triu(Q + Q.T, 1) if not np.allclose(Q, np.triu(Q)) else np.triu(Q, 1)
    d = np.diag(Q)
    qc = np.abs(np.concatenate([d[d != 0], pair[pair != 0]]))
    J = pair / 4.0
    h = -d / 2.0 - (pair.sum(axis=0) + pair.sum(axis=1)) / 4.0
    ic = np.abs(np.concatenate([h[np.abs(h) > 1e-12], J[J != 0]]))
    out = {"qubo_max": float(qc.max()) if qc.size else 0.0, "qubo_min": float(qc.min()) if qc.size else 0.0,
           "ising_hmax": float(np.abs(h).max()) if h.size else 0.0, "ising_Jmax": float(np.abs(J).max()) if J.size else 0.0,
           "ising_min": float(ic.min()) if ic.size else 0.0}
    out["qubo_range"] = out["qubo_max"] / out["qubo_min"] if out["qubo_min"] else 0.0
    out["ising_range"] = max(out["ising_hmax"], out["ising_Jmax"]) / out["ising_min"] if out["ising_min"] else 0.0
    # D-Wave-style autoscale: h in [-2, 2], J in [-1, 1]; an energy difference of 1 then becomes 1/scale
    scale = max(out["ising_hmax"] / 2.0, out["ising_Jmax"] / 1.0) or 1.0
    out["unit_gap_after_autoscale"] = 1.0 / scale
    return out
