"""CNF -> tensor network -> exact contraction (model counting), as in Kourtis, Chamon,
Mucciolo & Ruckenstein, "Fast counting with tensor networks" (arXiv:1805.00475), Dudek,
Duenas-Osorio & Vardi, "Efficient contraction of large tensor networks for weighted model
counting through graph decompositions" (arXiv:1908.04381), and the generic-tensor-network
framework of Liu, Gao, Cain, Lukin & Wang (arXiv:2205.03718):

  * each variable v carries one index `v{v}` of dimension 2. Because the same index is
    shared by *every* clause that mentions v, it is a hyper-edge: in einsum semantics a
    repeated index is summed once over the product of all its operands, which is exactly
    the action of an explicit rank-d COPY (generalized delta / GHZ) tensor. cotengra
    contracts hyper-index networks natively, so the copy tensors never have to be
    materialised as dense rank-d arrays (doing so is what makes the naive encoding
    intractable -- see README Section 6);
  * each clause becomes a rank-k "clause tensor" over the distinct variables it mentions:
    all ones except the single entry that falsifies every literal, which is 0;
  * each variable additionally carries a rank-1 "field" tensor: [1, 1] when the variable
    is free, [1, 0] / [0, 1] when it is clamped for a conditional count. Keeping this
    tensor present in every network makes the index/shape structure independent of which
    variables are clamped, so one contraction path serves the unconstrained count and
    every marginal query for the same formula. It also makes variables that occur in no
    clause contribute their factor of 2 automatically.

Contracting every index (empty output) therefore sums the product of all clause
indicators over all assignments: the exact number of models. No sampling, no truncation.

Counts exceed float64's range beyond ~2^1000, so contraction uses cotengra's
`strip_exponent=True` (log10 rescaling of every intermediate) and returns the count as
`mantissa * 10**exponent`; `check_zero=True` short-circuits exactly-UNSAT branches that
would otherwise produce NaN when the rescaling divides by zero.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import quimb.tensor as qtn

from .feature_models import CNF

#: Contraction width (log2 of the largest intermediate tensor) above which run.py refuses
#: to contract. A pairwise contraction transiently holds ~3 intermediates of 2**w float64
#: entries, so width 26 costs ~1.6 GB peak and width 28 ~6.4 GB (measured: one width-27
#: instance peaked at 3.5 GB RSS). 26 is the laptop budget used here.
DEFAULT_MAX_WIDTH = 26.0


def var_index(v: int) -> str:
    return f"v{v}"


def clause_tensor(lits: tuple[int, ...]) -> tuple[np.ndarray, list[int]] | None:
    """Dense indicator tensor of a clause over its *distinct* variables (ones everywhere
    except the one falsifying corner). Returns None for a tautological clause (contains
    both v and -v), which is the constant-1 tensor and can simply be dropped."""
    sign: dict[int, bool] = {}
    for lit in lits:
        v, s = abs(lit), lit > 0
        if v in sign and sign[v] != s:
            return None                       # tautology: always satisfied
        sign[v] = s
    vs = list(sign)
    t = np.ones((2,) * len(vs))
    t[tuple(0 if sign[v] else 1 for v in vs)] = 0.0   # the assignment falsifying all lits
    return t, vs


def field_tensor(fixed_bit: int | None) -> np.ndarray:
    if fixed_bit is None:
        return np.ones(2)
    t = np.zeros(2)
    t[fixed_bit] = 1.0
    return t


def build_tn(cnf: CNF, fixed: dict[int, int] | None = None) -> qtn.TensorNetwork:
    """Build the clause + hyper-index copy-tensor network for `cnf`. `fixed` optionally
    clamps 1-indexed variables to 0/1 (used for marginals / conditional counts) without
    changing the network's index structure."""
    fixed = fixed or {}
    tensors: list[qtn.Tensor] = []
    for ci, clause in enumerate(cnf.clauses):
        made = clause_tensor(clause)
        if made is None:
            continue
        data, vs = made
        tensors.append(qtn.Tensor(data, inds=[var_index(v) for v in vs], tags={f"CLAUSE{ci}"}))
    for v in range(1, cnf.n_vars + 1):
        tensors.append(qtn.Tensor(field_tensor(fixed.get(v)), inds=[var_index(v)], tags={f"VAR{v}", "FIELD"}))
    return qtn.TensorNetwork(tensors)


def tn_inputs(tn: qtn.TensorNetwork) -> tuple[tuple[tuple[str, ...], ...], tuple[np.ndarray, ...]]:
    """(index tuples, arrays) in one shared iteration order -- the order cotengra's
    contraction tree expects its `arrays` argument in."""
    ts = list(tn)
    return tuple(tuple(t.inds) for t in ts), tuple(t.data for t in ts)


@dataclass
class PathInfo:
    """A reusable contraction order for a given CNF structure. Clamping a variable changes
    tensor *data*, not the index/shape structure, so one path serves the unconstrained
    count and every marginal query for the same formula."""

    tree: object
    method: str                 # "cotengra-hyper" | "cotengra-greedy"
    width: float | None         # log2(size of largest intermediate tensor)
    flops: float | None
    log10_flops: float | None
    peak_size: float | None
    search_s: float
    n_tensors: int = 0
    n_indices: int = 0


def find_path(cnf: CNF, opt_time_budget: float = 5.0, seed: int = 0) -> PathInfo:
    """Search for a contraction order with cotengra's hyper-optimizer, capped at
    `opt_time_budget` seconds (falls back to its greedy pathfinder on any failure)."""
    inputs, _ = tn_inputs(build_tn(cnf))
    output: tuple[str, ...] = ()
    size_dict = {ix: 2 for inds in inputs for ix in inds}
    t0 = time.perf_counter()
    import cotengra as ctg
    method = "cotengra-hyper"
    try:
        opt = ctg.HyperOptimizer(max_time=opt_time_budget, progbar=False, parallel=False,
                                 on_trial_error="ignore", seed=seed)
        # go through `array_contract_tree` (not `opt.search`) so cotengra canonicalises the
        # hyper-index inputs; the tree returned by a bare `search` mis-parses multi-character
        # index names when it later builds pairwise einsum equations.
        tree = ctg.array_contract_tree(inputs, output, size_dict, optimize=opt)
    except Exception:
        method = "cotengra-greedy"
        tree = ctg.array_contract_tree(inputs, output, size_dict, optimize="greedy")
    search_s = time.perf_counter() - t0
    try:
        width = float(tree.contraction_width())
        flops = float(tree.total_flops())
        peak = float(tree.peak_size())
        log10_flops = math.log10(flops) if flops > 0 else 0.0
    except Exception:
        width = flops = peak = log10_flops = None
    return PathInfo(tree=tree, method=method, width=width, flops=flops, log10_flops=log10_flops,
                    peak_size=peak, search_s=search_s, n_tensors=len(inputs), n_indices=len(size_dict))


@dataclass
class CountResult:
    log10_count: float          # log10(#models); -inf when the formula is UNSAT
    count: float                # float64 value of the count (inf if it overflows)
    count_int: int | None       # exact integer when it is small enough to be exact in float64
    contract_s: float

    @property
    def is_unsat(self) -> bool:
        return self.log10_count == float("-inf")


#: Counts below 10**EXACT_LOG10 are recovered exactly by rounding the float64 value: the
#: relative error of the rescaled contraction is ~1e-15, so rounding is safe well past
#: 1e13. Verified against the DPLL counter up to 5_152_648_557_312 (log10 = 12.71).
EXACT_LOG10 = 13.0


def _finish(log10_count: float, contract_s: float) -> CountResult:
    if log10_count == float("-inf"):
        return CountResult(log10_count, 0.0, 0, contract_s)
    count = 10.0 ** log10_count if log10_count < 300 else float("inf")
    exact = int(round(count)) if log10_count <= EXACT_LOG10 else None
    return CountResult(log10_count, count, exact, contract_s)


def count(cnf: CNF, path: PathInfo, fixed: dict[int, int] | None = None) -> CountResult:
    """Exact model count of `cnf` (optionally conditioned on clamped `fixed` variables),
    reusing a contraction order found once by `find_path`."""
    _, arrays = tn_inputs(build_tn(cnf, fixed))
    t0 = time.perf_counter()
    mantissa, exponent = path.tree.contract(arrays, strip_exponent=True, check_zero=True)
    contract_s = time.perf_counter() - t0
    mantissa = float(mantissa)
    if mantissa == 0.0 or not math.isfinite(mantissa):
        return _finish(float("-inf"), contract_s)
    return _finish(math.log10(abs(mantissa)) + float(exponent), contract_s)


def marginal(cnf: CNF, var: int, path: PathInfo, denom: CountResult | None = None) -> tuple[float, CountResult]:
    """P(feature `var` = 1 | cnf): re-contract with that variable clamped to 1 and divide
    by the unconstrained count (pass `denom` to avoid recomputing it)."""
    denom = denom or count(cnf, path)
    numer = count(cnf, path, fixed={var: 1})
    if denom.is_unsat:
        return float("nan"), numer
    p = 0.0 if numer.is_unsat else 10.0 ** (numer.log10_count - denom.log10_count)
    return p, numer


def feature_probabilities(cnf: CNF, path: PathInfo, denom: CountResult | None = None) -> dict[str, float]:
    """Inclusion probability of every feature: the fraction of valid products containing it."""
    denom = denom or count(cnf, path)
    return {cnf.var_names[v - 1]: marginal(cnf, v, path, denom)[0] for v in range(1, cnf.n_vars + 1)}
