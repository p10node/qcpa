"""Wi-Fi channel/bandwidth assignment on AP interference graphs.

5 GHz: the spectrum is S contiguous 20-MHz slots (e.g. S = 8 for UNII-1 + UNII-2A, channels 36..64); AP i demands
w_i ∈ {1, 2, 4} slots (20 / 40 / 80 MHz) and may start only at multiples of w_i (802.11ac channel-bonding alignment),
so it has S / w_i options: this is a spectrum-assignment problem with contiguity, the same structure as routing-and-
spectrum assignment in elastic optical networks (which is where the QUBO literature for it comes from, arXiv:2211.00317).
2.4 GHz: three non-overlapping channels (1, 6, 11): plain weighted graph colouring, used for the 18-qubit QAOA arm.

Interference graph: APs uniformly in a W x H floor; edge weight g_ij = min(1, (d0 / d_ij)^alpha) for d_ij < R (indoor
path-loss exponent alpha = 3, reference d0 = 10 m; ITU-R P.1238 order of magnitude). Objective: minimise
I(x) = sum_{i<j} g_ij * |block_i ∩ block_j| (proximity-weighted overlapping 20-MHz slots)."""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np


@dataclass
class Instance:
    name: str
    band: str                     # "5ghz" | "2.4ghz"
    S: int                        # slots (5 GHz) or channels (2.4 GHz)
    widths: np.ndarray            # per AP (slots); all 1 in 2.4 GHz
    pos: np.ndarray               # (n, 2) metres
    G: np.ndarray                 # (n, n) interference weights, 0 on diagonal and beyond range

    @property
    def n(self) -> int:
        return len(self.widths)

    def options(self, i: int) -> list[int]:
        """Allowed start slots for AP i."""
        w = int(self.widths[i])
        return list(range(0, self.S - w + 1, w))

    def block(self, i: int, start: int) -> set:
        return set(range(start, start + int(self.widths[i])))

    def overlap(self, i: int, a: int, j: int, b: int) -> int:
        return len(self.block(i, a) & self.block(j, b))

    def interference(self, assign) -> float:
        tot = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.G[i, j] > 0:
                    tot += self.G[i, j] * self.overlap(i, int(assign[i]), j, int(assign[j]))
        return float(tot)

    def is_valid(self, assign) -> bool:
        return all(int(assign[i]) in self.options(i) for i in range(self.n))

    def n_assignments(self) -> int:
        return int(np.prod([len(self.options(i)) for i in range(self.n)]))

    def stats(self) -> dict:
        deg = (self.G > 0).sum(axis=1)
        return {"n": self.n, "S": self.S, "band": self.band, "n_edges": int((self.G > 0).sum() // 2), "mean_degree": float(deg.mean()),
                "max_degree": int(deg.max()), "mean_width": float(self.widths.mean()), "n_options_total": int(sum(len(self.options(i)) for i in range(self.n))),
                "n_assignments": self.n_assignments()}


def floor_instance(n: int, rng: np.random.Generator, band: str = "5ghz", S: int = 8, W: float = 60.0, H: float = 40.0,
                   R: float = 25.0, d0: float = 10.0, alpha: float = 3.0, width_probs=(0.3, 0.4, 0.3), name: str = "") -> Instance:
    pos = np.column_stack([rng.uniform(0, W, n), rng.uniform(0, H, n)])
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    G = np.where((d < R) & (d > 0), np.minimum(1.0, (d0 / np.maximum(d, 1e-9)) ** alpha), 0.0)
    if band == "5ghz":
        widths = rng.choice([1, 2, 4], size=n, p=width_probs)
    else:
        widths = np.ones(n, dtype=int); S = 3
    return Instance(name or f"{band}-n{n}", band, S, widths.astype(int), pos, G)


def enumerate_optimum(inst: Instance, max_assignments: int = 400_000) -> tuple[float, tuple] | None:
    if inst.n_assignments() > max_assignments:
        return None
    best, ba = np.inf, None
    for assign in itertools.product(*[inst.options(i) for i in range(inst.n)]):
        v = inst.interference(assign)
        if v < best - 1e-12:
            best, ba = v, assign
    return best, ba
