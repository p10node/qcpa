"""2D square-lattice HP model with a turn (bond-direction) encoding.

Bead i = 0 ... N-1 of a sequence s in {H,P}^N sits on a Z^2 lattice site p_i.
Bonds b_1 ... b_{N-1} are unit lattice vectors, p_{i+1} = p_i + b_{i+1}.

Encoding (documented choice, see README 2.2)
-------------------------------------------
* b_1 is fixed to +x  (kills translation and the 4-fold rotation),
* b_2 is restricted to {+x, +y}          -> 1 bit  (kills the reflection about
  the x-axis; the two removed values are -y, the mirror image of +y, and -x,
  an immediate backtrack that always self-overlaps -> no self-avoiding walk is
  lost),
* b_3 ... b_{N-1} are free               -> 2 bits each.

  n_qubits(N) = 2 (N - 3) + 1 = 2N - 5      (N=6 -> 7, ..., N=10 -> 15)

Bit order follows the qcore convention: bitstring index q is qubit q and qubit 0
is the most significant bit of the statevector index, i.e.
bit_q(k) = (k >> (n - 1 - q)) & 1.

Energies
--------
contacts_all(x)   #{(i,j): j >= i+2, s_i = s_j = H, |p_i - p_j|_1 = 1}
contacts_clean(x) same, but only between beads that are alone on their site
overlaps(x)       #{(i,j): i < j, p_i = p_j}
backtracks(x)     #{j: b_{j+1} = -b_j}
distinct(x)       number of distinct occupied lattice sites

E_true = -contacts_all  if overlaps = 0 else +inf
E_pen  = -contacts_all + lam * overlaps + mu * backtracks
E_free = -contacts_clean + lam1 * (N - distinct)

Both E_pen and E_free coincide with E_true on every feasible bitstring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# direction index -> lattice step. 0:+x (R) 1:-x (L) 2:+y (U) 3:-y (D)
DIRS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)
DIR_NAMES = "RLUD"
OPPOSITE = np.array([1, 0, 3, 2])
# 20-mer benchmark of Unger & Moult (1993) / Beutler & Dill (1996); we use prefixes
BENCH20 = "HPHPPHHPHPPHPHHPPHPH"


def n_qubits(N: int) -> int:
    if N < 3:
        raise ValueError("N >= 3")
    return 2 * N - 5


def enumerate_bits(n: int) -> np.ndarray:
    """(2^n, n) uint8 array; row k, column q = qubit q of statevector index k (qubit 0 = MSB)."""
    k = np.arange(1 << n, dtype=np.int64)
    return ((k[:, None] >> np.arange(n - 1, -1, -1)[None, :]) & 1).astype(np.uint8)


def bits_to_bonds(bits: np.ndarray, N: int) -> np.ndarray:
    """(M, n) bits -> (M, N-1) direction indices."""
    M = bits.shape[0]
    bonds = np.zeros((M, N - 1), dtype=np.int64)          # b_1 = +x
    bonds[:, 1] = np.where(bits[:, 0] == 1, 2, 0)          # b_2 in {+x, +y}
    for j in range(2, N - 1):
        bonds[:, j] = 2 * bits[:, 2 * j - 3] + bits[:, 2 * j - 2]
    return bonds


def bonds_to_positions(bonds: np.ndarray) -> np.ndarray:
    """(M, N-1) direction indices -> (M, N, 2) integer lattice positions starting at the origin."""
    steps = DIRS[bonds]                                     # (M, N-1, 2)
    M = bonds.shape[0]
    pos = np.zeros((M, bonds.shape[1] + 1, 2), dtype=np.int64)
    np.cumsum(steps, axis=1, out=pos[:, 1:, :])
    return pos


def decode(bits: np.ndarray, N: int) -> np.ndarray:
    """(M, n) bits -> (M, N, 2) positions."""
    return bonds_to_positions(bits_to_bonds(bits, N))


def bitstring_to_bits(s: str) -> np.ndarray:
    return np.array([[int(c) for c in s]], dtype=np.uint8)


def walk_string(bits_row: np.ndarray, N: int) -> str:
    b = bits_to_bonds(bits_row[None, :], N)[0]
    return "".join(DIR_NAMES[d] for d in b)


@dataclass
class Landscape:
    """Full 2^n diagonal of every objective for one sequence."""
    seq: str
    N: int
    n: int
    lam: float
    mu: float
    lam1: float
    positions: np.ndarray        # (M, N, 2)
    contacts_all: np.ndarray     # (M,)
    contacts_clean: np.ndarray   # (M,)
    overlaps: np.ndarray         # (M,)
    backtracks: np.ndarray       # (M,)
    distinct: np.ndarray         # (M,)
    feasible: np.ndarray         # (M,) bool
    E_true: np.ndarray           # (M,) float, +inf on infeasible
    E_pen: np.ndarray            # (M,) float
    E_free: np.ndarray           # (M,) float
    meta: dict = field(default_factory=dict)

    @property
    def M(self) -> int:
        return self.feasible.size

    @property
    def E_min(self) -> float:
        return float(self.E_true.min())

    @property
    def optimal(self) -> np.ndarray:
        return self.feasible & (self.E_true == self.E_min)

    def penalty_diag(self, lam: float, mu: float) -> np.ndarray:
        return -self.contacts_all + lam * self.overlaps + mu * self.backtracks

    def free_diag(self, lam1: float) -> np.ndarray:
        return -self.contacts_clean + lam1 * (self.N - self.distinct)


def h_pairs(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays of the (i, j) pairs that can ever form an H-H contact (j >= i+2, both H)."""
    N = len(seq)
    ii, jj = [], []
    for i in range(N):
        for j in range(i + 2, N):
            if seq[i] == "H" and seq[j] == "H":
                ii.append(i); jj.append(j)
    return np.array(ii, dtype=np.int64), np.array(jj, dtype=np.int64)


def build_landscape(seq: str, lam: float = 2.0, mu: float = 1.0, lam1: float = 1.0) -> Landscape:
    """Exhaustive diagonal of all objectives over the 2^n turn bitstrings."""
    N = len(seq)
    n = n_qubits(N)
    bits = enumerate_bits(n)
    pos = decode(bits, N)                                   # (M, N, 2)
    M = pos.shape[0]
    # site code (positions are bounded by +-N)
    code = (pos[:, :, 0] + N) * (4 * N) + (pos[:, :, 1] + N)          # (M, N)
    eq = code[:, :, None] == code[:, None, :]                          # (M, N, N)
    mult = eq.sum(axis=2)                                              # beads sharing bead i's site
    overlaps = ((mult.sum(axis=1) - N) // 2).astype(np.int64)
    clean = mult == 1
    # number of distinct occupied sites, via sorted runs
    scode = np.sort(code, axis=1)
    distinct = 1 + (scode[:, 1:] != scode[:, :-1]).sum(axis=1)
    ii, jj = h_pairs(seq)
    if ii.size:
        d = (np.abs(pos[:, ii, 0] - pos[:, jj, 0]) + np.abs(pos[:, ii, 1] - pos[:, jj, 1]))
        touch = d == 1
        contacts_all = touch.sum(axis=1).astype(np.int64)
        contacts_clean = (touch & clean[:, ii] & clean[:, jj]).sum(axis=1).astype(np.int64)
    else:
        contacts_all = np.zeros(M, dtype=np.int64)
        contacts_clean = np.zeros(M, dtype=np.int64)
    bonds = bits_to_bonds(bits, N)
    backtracks = (bonds[:, 1:] == OPPOSITE[bonds[:, :-1]]).sum(axis=1).astype(np.int64)
    feasible = overlaps == 0
    E_true = np.where(feasible, -contacts_all.astype(float), np.inf)
    L = Landscape(seq=seq, N=N, n=n, lam=lam, mu=mu, lam1=lam1, positions=pos,
                  contacts_all=contacts_all, contacts_clean=contacts_clean, overlaps=overlaps,
                  backtracks=backtracks, distinct=distinct, feasible=feasible, E_true=E_true,
                  E_pen=-contacts_all + lam * overlaps + mu * backtracks,
                  E_free=-contacts_clean + lam1 * (N - distinct))
    return L


# ------------------------------------------------------------------ audit helpers
def argmin_report(L: Landscape, diag: np.ndarray) -> dict:
    """Is the minimiser of a surrogate objective a feasible walk, and is it HP-optimal?"""
    emin = float(diag.min())
    arg = np.flatnonzero(diag == emin)
    feas = L.feasible[arg]
    opt = L.optimal[arg]
    return {
        "E_surrogate_min": emin,
        "n_argmin": int(arg.size),
        "argmin_feasible_frac": float(feas.mean()),
        "argmin_optimal_frac": float(opt.mean()),
        "any_argmin_feasible": bool(feas.any()),
        "all_argmin_feasible": bool(feas.all()),
        "any_argmin_optimal": bool(opt.any()),
        "all_argmin_optimal": bool(opt.all()),
        # best HP energy reachable by breaking ties in the surrogate's favour
        "best_true_energy_in_argmin": (float(L.E_true[arg].min()) if feas.any() else None),
        "spurious_contacts": int(L.contacts_all[arg].max()),
    }


def audit(L: Landscape, lams=(1.0, 2.0, 3.0, 5.0), lam1s=(0.0, 1.0, 2.0)) -> dict:
    out = {
        "N": L.N, "n_qubits": L.n, "n_bitstrings": int(L.M),
        "E_min": L.E_min, "n_optimal": int(L.optimal.sum()),
        "n_feasible": int(L.feasible.sum()), "frac_feasible": float(L.feasible.mean()),
        "max_contacts_any_bitstring": int(L.contacts_all.max()),
        "max_contacts_feasible": int(L.contacts_all[L.feasible].max()),
        "penalty": argmin_report(L, L.E_pen),
        "free": argmin_report(L, L.E_free),
        "penalty_sweep": {}, "free_sweep": {},
    }
    for lam in lams:
        out["penalty_sweep"][str(lam)] = argmin_report(L, L.penalty_diag(lam, L.mu))
    for lam1 in lam1s:
        out["free_sweep"][str(lam1)] = argmin_report(L, L.free_diag(lam1))
    for key, sweep in (("lam_min_correct", out["penalty_sweep"]), ("lam1_min_correct", out["free_sweep"])):
        ok = [float(k) for k, v in sweep.items() if v["all_argmin_feasible"] and v["all_argmin_optimal"]]
        out[key] = min(ok) if ok else None
    for key in ("penalty", "free"):
        out[key]["surrogate_min_below_true_optimum"] = bool(out[key]["E_surrogate_min"] < L.E_min)
    return out


# ------------------------------------------------------------------ sequences
def _can_contact(seq: str) -> bool:
    """True iff some H-H pair has odd separation >= 3 (lattice parity: even separations never touch)."""
    N = len(seq)
    return any(seq[i] == seq[j] == "H" and (j - i) % 2 == 1
               for i in range(N) for j in range(i + 3, N))


def benchmark_sequences(N: int, seed: int = 0, n_random: int = 3) -> list[tuple[str, str]]:
    """(name, sequence) pairs: benchmark prefix, all-H, H-core, and n_random seeded random ones."""
    out = [("bench", BENCH20[:N]), ("allH", "H" * N), ("core", "P" + "H" * (N - 2) + "P")]
    rng = np.random.default_rng(seed * 1000 + N)
    seen = {s for _, s in out}
    k = 0
    while k < n_random:
        s = "".join("H" if b else "P" for b in rng.integers(0, 2, N))
        if s in seen or s.count("H") < 3 or not _can_contact(s):
            continue
        seen.add(s)
        out.append((f"rand{k}", s))
        k += 1
    return out
