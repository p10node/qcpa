"""Decoders under comparison.

- MWPM: PyMatching 2 / sparse blossom (Higgott & Gidney, arXiv:2303.15933) on the matching graph
  of the *decomposed* Stim detector error model (hyperedges split into graph edges). Only defined
  when every error mechanism flips <= 2 detectors after decomposition; not applicable to the BB
  codes (every qubit is in 3 checks of each type).
- MWPM-corr: PyMatching 2.4's `enable_correlations=True` two-pass correlated matching (edges that
  are halves of the same decomposed hyperedge, e.g. the X and Z parts of a Y error, are re-weighted
  after a first matching; cf. Fowler, arXiv:1310.0863). The strongest matching baseline here.
- BP: belief propagation, min-sum (scaling 0.625) and product-sum, parallel schedule, from Roffe's
  `ldpc` package v2 (C++ core; Roffe et al., PRR 2, 043423 (2020)).
- BP+OSD: BP followed, when BP does not converge to a syndrome-consistent output, by ordered-
  statistics decoding (Panteleev & Kalachev, Quantum 5, 585 (2021), arXiv:1904.02703): OSD-0 and
  OSD-CS ("combination sweep") of order lambda. One `BpOsdDecoder(osd_method="osd_cs")` call
  exposes the BP hard decision, the OSD-0 solution and the OSD-CS solution for the same shot,
  which is how the three are scored on identical BP runs.
- ILP: exact minimum-weight decoding, min sum_j w_j e_j s.t. H e = s (mod 2), linearised as
  H e - 2 z = s with integer slack z (HiGHS via scipy.optimize.milp). With w_j = log((1-p_j)/p_j)
  this is the most-likely-*error* decoder; it is not the degenerate maximum-likelihood (most likely
  *coset*) decoder, which is #P-hard in general.
- Controls: no decoder (predict "no flip") and a uniformly random syndrome-consistent correction.
"""
from __future__ import annotations

import time

import numpy as np
import pymatching
import stim
from ldpc import BpDecoder, BpOsdDecoder
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, csr_matrix, hstack, identity

MS_SCALING = 0.625       # ldpc's sinter default for min-sum
DEFAULT_MAX_ITER = 50    # same BP iteration budget for every BP-based decoder
DEFAULT_OSD_ORDER = 7


class MWPMDecoder:
    def __init__(self, circuit: stim.Circuit, correlated: bool = False):
        self.dem = circuit.detector_error_model(decompose_errors=True)
        self.correlated = correlated
        self.matching = pymatching.Matching.from_detector_error_model(self.dem, enable_correlations=correlated)

    def decode_batch(self, S: np.ndarray) -> np.ndarray:
        return self.matching.decode_batch(S, enable_correlations=self.correlated).astype(np.uint8)

    def decode_one(self, s: np.ndarray) -> np.ndarray:
        return self.matching.decode(s, enable_correlations=self.correlated)

    def decode_with_weight(self, s: np.ndarray):
        pred, w = self.matching.decode(s, return_weight=True)
        return pred.astype(np.uint8), float(w)


def mwpm_applicability(H: np.ndarray) -> str:
    """Try to build a PyMatching graph from a check matrix; return the error text if refused."""
    try:
        pymatching.Matching(csc_matrix(H))
        return "ok"
    except Exception as ex:   # pragma: no cover - message is data
        return f"{type(ex).__name__}: {ex}"


class BpOsdGroup:
    """One BP(min-sum) run per shot, scored three ways: BP alone, BP+OSD-0, BP+OSD-CS(order)."""

    members = ("bp_ms", "bposd0", "bposd_cs")

    def __init__(self, H, priors, max_iter: int = DEFAULT_MAX_ITER, osd_order: int = DEFAULT_OSD_ORDER,
                 osd_method: str = "osd_cs"):
        self.n = H.shape[1]
        self.dec = BpOsdDecoder(csc_matrix(H), error_channel=list(map(float, priors)), max_iter=max_iter,
                                bp_method="minimum_sum", ms_scaling_factor=MS_SCALING, schedule="parallel",
                                osd_method=osd_method, osd_order=osd_order)

    def decode(self, s: np.ndarray):
        if not s.any():
            z = np.zeros(self.n, dtype=np.uint8)
            return {"bp_ms": z, "bposd0": z, "bposd_cs": z}, True
        out = self.dec.decode(s).astype(np.uint8)
        bp = np.asarray(self.dec.bp_decoding, dtype=np.uint8)
        conv = bool(self.dec.converge)
        osd0 = bp if conv else np.asarray(self.dec.osd0_decoding, dtype=np.uint8)
        return {"bp_ms": bp, "bposd0": osd0, "bposd_cs": out}, conv


class SingleBp:
    """A lone decoder with a `.decode(s) -> correction` (for timing and the product-sum arm)."""

    def __init__(self, H, priors, kind: str, max_iter: int = DEFAULT_MAX_ITER, osd_order: int = DEFAULT_OSD_ORDER):
        pr = list(map(float, priors))
        self.n = H.shape[1]
        Hs = csc_matrix(H)
        if kind == "bp_ms":
            self.dec = BpDecoder(Hs, error_channel=pr, max_iter=max_iter, bp_method="minimum_sum",
                                 ms_scaling_factor=MS_SCALING, schedule="parallel")
        elif kind == "bp_ps":
            self.dec = BpDecoder(Hs, error_channel=pr, max_iter=max_iter, bp_method="product_sum", schedule="parallel")
        elif kind == "bposd0":
            self.dec = BpOsdDecoder(Hs, error_channel=pr, max_iter=max_iter, bp_method="minimum_sum",
                                    ms_scaling_factor=MS_SCALING, osd_method="osd0", osd_order=0)
        elif kind == "bposd_cs":
            self.dec = BpOsdDecoder(Hs, error_channel=pr, max_iter=max_iter, bp_method="minimum_sum",
                                    ms_scaling_factor=MS_SCALING, osd_method="osd_cs", osd_order=osd_order)
        else:
            raise ValueError(kind)

    def decode(self, s: np.ndarray) -> np.ndarray:
        return np.asarray(self.dec.decode(s), dtype=np.uint8)

    @property
    def converged(self) -> bool:
        return bool(self.dec.converge)


class ILPDecoder:
    """Exact minimum-weight decoding by integer linear programming (HiGHS)."""

    def __init__(self, H, weights, time_limit: float = 10.0):
        H = np.asarray(H, dtype=np.uint8)
        self.m, self.n = H.shape
        self.w = np.asarray(weights, dtype=float)
        assert np.all(self.w > 0), "weights must be positive (p < 1/2)"
        self.A = hstack([csr_matrix(H.astype(float)), -2.0 * identity(self.m, format="csr")]).tocsr()
        self.c = np.concatenate([self.w, np.zeros(self.m)])
        ub = np.concatenate([np.ones(self.n), np.floor(H.sum(axis=1) / 2.0)])
        self.bounds = Bounds(np.zeros(self.n + self.m), ub)
        self.integrality = np.ones(self.n + self.m)
        self.time_limit = time_limit

    def decode(self, s: np.ndarray):
        """Returns (correction, weight, status) with status in {"trivial", "optimal", "time_limit", "failed"}."""
        s = np.asarray(s)
        if not s.any():
            return np.zeros(self.n, dtype=np.uint8), 0.0, "trivial"
        sf = s.astype(float)
        r = milp(self.c, constraints=LinearConstraint(self.A, sf, sf), integrality=self.integrality,
                 bounds=self.bounds, options={"time_limit": self.time_limit, "mip_rel_gap": 0.0, "disp": False})
        if r.x is None:
            return np.zeros(self.n, dtype=np.uint8), float("nan"), "failed"
        e = np.round(r.x[: self.n]).astype(np.uint8)
        status = "optimal" if r.status == 0 else "time_limit"
        return e, float(self.w @ e), status


def matching_graph_ilp(matching: pymatching.Matching, num_detectors: int, time_limit: float = 10.0):
    """ILP over the *matching graph itself* (edges + boundary edges): min sum w_e x_e with each
    detector's incident-edge parity equal to its syndrome bit. Its optimum equals the MWPM weight,
    which the tests use to check PyMatching's exactness on its own graph."""
    edges = matching.edges()
    n = len(edges)
    H = np.zeros((num_detectors, n), dtype=np.uint8)
    w = np.zeros(n)
    for j, (u, v, data) in enumerate(edges):
        H[u, j] ^= 1
        if v is not None:
            H[v, j] ^= 1
        w[j] = data["weight"]
    return ILPDecoder(H, w, time_limit=time_limit)
