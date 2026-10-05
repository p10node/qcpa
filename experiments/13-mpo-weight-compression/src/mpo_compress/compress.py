"""Compressed weight parameterisations, all obeying the `mlp.Dense` layer interface.

MPO (tensor-train) is the method under test; truncated SVD, magnitude pruning, uniform
int8/int4 quantisation and a random-MPO control are the baselines.  Every method is
budget-matched to the MPO parameter count of the same layer at the same bond dimension chi,
except quantisation, which keeps all m*n values but at fewer bits (reported both ways).
"""
from __future__ import annotations

import time

import numpy as np

from .mpo import (choose_factorisation, matrix_to_mpo, mpo_to_matrix, mpo_num_params,
                  mpo_bond_dims, mpo_core_grads, mpo_flops, mpo_matvec, random_mpo)

__all__ = ["MPOLayer", "SVDLayer", "PruneLayer", "QuantLayer", "make_layer", "mpo_budget",
           "METHODS", "compress_net", "layer_report"]

METHODS = ("mpo", "svd", "prune", "int8", "int4", "random_mpo")


# --------------------------------------------------------------------------------------
class MPOLayer:
    kind = "mpo"

    def __init__(self, W, b, chi, d=None, rng=None, random_control=False):
        self.m, self.n = W.shape
        self.out_dims, self.in_dims = choose_factorisation(self.m, self.n, d)
        self.chi = int(chi)
        cores = matrix_to_mpo(W, self.in_dims, self.out_dims, chi)
        if random_control:
            cores = random_mpo(cores, rng, W)
            self.kind = "random_mpo"
        self.cores = [np.ascontiguousarray(c) for c in cores]
        self.b = b.copy()

    def matrix(self):
        return mpo_to_matrix(self.cores, self.m, self.n)

    def __call__(self, x):
        """Forward by contracting the cores with the input, never forming W (see mpo_matvec)."""
        return mpo_matvec(self.cores, x, self.m) + self.b

    def params(self):
        return self.cores + [self.b]

    def grads(self, gW, gb):
        return mpo_core_grads(self.cores, gW, self.m, self.n) + [gb]

    def n_weight_params(self):
        return mpo_num_params(self.cores)

    def n_weight_bits(self):
        return 32 * self.n_weight_params()

    def flops(self, batch=1):
        return mpo_flops(self.cores, batch)

    def info(self):
        return {"chi": self.chi, "bond_dims": mpo_bond_dims(self.cores),
                "out_dims": list(self.out_dims), "in_dims": list(self.in_dims)}


# --------------------------------------------------------------------------------------
class SVDLayer:
    """W ~ A @ B with A (m, r), B (r, n): the optimal rank-r approximation (Eckart-Young)."""
    kind = "svd"

    def __init__(self, W, b, rank):
        self.m, self.n = W.shape
        r = int(max(1, min(rank, min(W.shape))))
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        sq = np.sqrt(S[:r])
        self.A = np.ascontiguousarray(U[:, :r] * sq)
        self.B = np.ascontiguousarray(sq[:, None] * Vt[:r])
        self.rank = r
        self.b = b.copy()

    def matrix(self):
        return self.A @ self.B

    def params(self):
        return [self.A, self.B, self.b]

    def grads(self, gW, gb):
        return [gW @ self.B.T, self.A.T @ gW, gb]

    def n_weight_params(self):
        return int(self.A.size + self.B.size)

    def n_weight_bits(self):
        return 32 * self.n_weight_params()

    def flops(self, batch=1):
        return int(2 * batch * self.rank * (self.m + self.n))

    def info(self):
        return {"rank": self.rank}


# --------------------------------------------------------------------------------------
class PruneLayer:
    """Unstructured magnitude pruning: keep the k largest |w| (Han et al. 2015)."""
    kind = "prune"

    def __init__(self, W, b, k):
        self.m, self.n = W.shape
        k = int(max(1, min(k, W.size)))
        thresh_idx = np.argpartition(-np.abs(W).ravel(), k - 1)[:k]
        mask = np.zeros(W.size, dtype=bool)
        mask[thresh_idx] = True
        self.mask = mask.reshape(W.shape)
        self.W = W * self.mask
        self.k = k
        self.b = b.copy()

    def matrix(self):
        return self.W * self.mask

    def params(self):
        return [self.W, self.b]

    def grads(self, gW, gb):
        return [gW * self.mask, gb]

    def n_weight_params(self):
        return int(self.k)

    def n_weight_bits(self):
        # values at fp32 + a CSR-style column index per non-zero
        return int(self.k * (32 + max(1, int(np.ceil(np.log2(self.n))))))

    def flops(self, batch=1):
        return int(2 * batch * self.k)

    def info(self):
        return {"nnz": self.k, "density": self.k / (self.m * self.n)}


# --------------------------------------------------------------------------------------
class QuantLayer:
    """Uniform symmetric per-tensor absmax quantisation to `bits` bits.

    Trained (when healing) with a straight-through estimator (Bengio et al. 2013): the forward
    pass uses the quantised weights, the backward pass updates the fp32 master copy.
    """
    kind = "quant"

    def __init__(self, W, b, bits):
        self.m, self.n = W.shape
        self.bits = int(bits)
        self.W = W.copy()
        self.b = b.copy()
        self.kind = f"int{self.bits}"

    def _quantise(self, W):
        qmax = 2 ** (self.bits - 1) - 1
        s = np.abs(W).max() / qmax if np.abs(W).max() > 0 else 1.0
        return np.clip(np.round(W / s), -qmax, qmax) * s

    def matrix(self):
        return self._quantise(self.W)

    def params(self):
        return [self.W, self.b]

    def grads(self, gW, gb):
        return [gW, gb]

    def n_weight_params(self):
        """Effective parameters at 32-bit-equivalent storage."""
        return int(round(self.m * self.n * self.bits / 32))

    def n_weight_bits(self):
        return int(self.m * self.n * self.bits + 32)      # + one fp32 scale

    def flops(self, batch=1):
        return int(2 * batch * self.m * self.n)           # same MAC count, cheaper arithmetic

    def info(self):
        return {"bits": self.bits, "stored_values": self.m * self.n}


# --------------------------------------------------------------------------------------
def make_layer(method: str, W, b, chi: int, d=None, rng=None, budget: int | None = None):
    """Build a compressed layer.  `budget` (parameter count) defaults to the MPO's at `chi`."""
    if method in ("mpo", "random_mpo"):
        return MPOLayer(W, b, chi, d=d, rng=rng, random_control=(method == "random_mpo"))
    if method == "svd":
        m, n = W.shape
        return SVDLayer(W, b, max(1, budget // (m + n)))
    if method == "prune":
        return PruneLayer(W, b, budget)
    if method in ("int8", "int4"):
        return QuantLayer(W, b, 8 if method == "int8" else 4)
    raise ValueError(f"unknown method {method}")


def mpo_budget(W, chi, d=None) -> int:
    out_dims, in_dims = choose_factorisation(W.shape[0], W.shape[1], d)
    return mpo_num_params(matrix_to_mpo(W, in_dims, out_dims, chi))


def compress_net(net, method: str, chi: int, layers=None, d=None, rng=None):
    """Return a copy of `net` with the chosen layers replaced, plus per-layer diagnostics."""
    new = net.copy()
    targets = range(len(net.layers)) if layers is None else layers
    rep = {}
    for i in targets:
        W = np.asarray(net.layers[i].matrix(), dtype=float)
        b = np.asarray(net.layers[i].b, dtype=float)
        budget = mpo_budget(W, chi, d) if method in ("svd", "prune") else None
        t0 = time.perf_counter()
        lay = make_layer(method, W, b, chi, d=d, rng=rng, budget=budget)
        dt = time.perf_counter() - t0
        new.layers[i] = lay
        W_hat = lay.matrix()
        rep[i] = {"method": lay.kind, "shape": [int(W.shape[0]), int(W.shape[1])],
                  "params_orig": int(W.size), "params": int(lay.n_weight_params()),
                  "bits": int(lay.n_weight_bits()),
                  "ratio": lay.n_weight_params() / W.size,
                  "bit_ratio": lay.n_weight_bits() / (32 * W.size),
                  "rel_fro_err": float(np.linalg.norm(W - W_hat) / (np.linalg.norm(W) + 1e-30)),
                  "compress_s": dt, "flops_dense": int(2 * W.size), "flops": int(lay.flops(1)),
                  **lay.info()}
    return new, rep


def layer_report(net, rep) -> dict:
    """Model-level totals: weight params, bits and inference FLOPs, vs the dense original."""
    p_orig = sum(int(np.prod(np.shape(l.matrix()))) for l in net.layers)
    p = net.n_weight_params()
    bits = sum(l.n_weight_bits() if hasattr(l, "n_weight_bits") else 32 * l.n_weight_params()
               for l in net.layers)
    return {
        "params": int(p), "params_orig": int(p_orig), "ratio": p / p_orig,
        "bits": int(bits), "bit_ratio": bits / (32 * p_orig),
        "flops": int(net.flops(1)), "flops_dense": int(2 * p_orig),
        "compress_s": float(sum(r["compress_s"] for r in rep.values())),
        "max_rel_fro_err": float(max((r["rel_fro_err"] for r in rep.values()), default=0.0)),
    }
