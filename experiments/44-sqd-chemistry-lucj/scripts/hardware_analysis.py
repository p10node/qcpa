"""Offline analysis of the ibm_fez SQD record: do the device samples carry information beyond structure-free controls?

Classical only. Reads `results/hardware/exp44-sqd-lucj_<backend>_<JOB>.json` (written by scripts/hardware_run_ibm.py
through qcore.hwjob), never contacts IBM, and pushes every sample set through the identical SQD call of the record's
analysis (`analysis.sqd_config`: spin-symmetrised, 1 batch, 2 000 / 1 000 samples per batch at 32 / 20 q, <= 5
recovery iterations, carry-over 1e-4, cap K on single-spin strings).

Sample sets ("arms"); every control is drawn fresh per replicate with its own seed:

  device            the device shots (`orb` register; ancilla flag = any bridge ancilla read 1)
  uniform           uniformly random 2N-bit strings (the record's `uniform_same_shots` control)
  uniform_nmatched  per shot the (n_alpha, n_beta) of a device shot, occupied orbitals uniformly random: carries only
                    the device's particle-number distribution (same right-sector fraction) -> the fair control for
                    "is the gain the right-sector filtering?"
  uniform_sector    every shot uniform in the (5, 5) sector (perfect number conservation, no other information)
  exc_matched       per shot the holes / particles counts of a device shot relative to HF in each spin, which orbitals
                    uniformly random: particle number + excitation rank (closeness to HF), no orbital identity
  hf_flip           HF with independent bit flips at the device's measured per-qubit flip rates (product of the
                    device's one-qubit marginals; a 2N-parameter classical surrogate fitted to the device)
  hf_flip_flat      HF with independent bit flips at one rate, the device's mean flip rate (a 1-parameter surrogate)
  hf_flip_load      HF with independent flips at rates p_q = a + b x_q, x_q = number of logical two-qubit gates on qubit q
                    (known from the circuit before any run); a, b least-squares fitted to the device's flip rates
  hf_flip_ccsd      the same with x_q = |<n_q>_CCSD - n_q^HF| (classical CCSD 1-RDM in the same active space)
  hf_mix            exactly HF with probability f_HF (the device's fraction of exactly-HF shots), otherwise HF + independent
                    flips at the per-qubit rates of the device's non-HF shots (product of marginals + error-free shots)
  hf_mix_ccsd       the same with CCSD-shaped rates (a + b x_q fitted to the non-HF shots): 3 numbers from the device
  cisd              |c_I|^2 of the CISD wavefunction (classical sampler, as in run.py)
  fci_oracle        |c_I|^2 of the exact ground state (as in run.py)
  lucj_ideal        exact samples of the noiseless LUCJ circuit that was actually submitted (same alpha-beta pairs)

Conditions:

  disjoint  equal shots: the device's shots split into m disjoint blocks of n_sub; each control m fresh draws of n_sub;
            also ancilla-clean and ancilla-flagged blocks of the same n_sub
  full      all shots: device with n_seed SQD seeds, each control n_seed fresh draws
  flag      ancilla post-selection at equal shots: all clean shots (n_seed SQD seeds) vs random subsets of all shots
            of the same size
  eqdim     all shots, K set so that the subspace dimension equals the cisd / fci_oracle arms' (those samplers
            saturate below K_headline^2)
  ktrace    all shots at the other K of the grid
  iter10    max_iterations = 10 (does the uniform control just need more recovery iterations?)
  reproduce the record's own device call (same seed) -> must give the record's energy

    uv run python scripts/hardware_analysis.py --job db3ll2svf2bc73ctdesg            # ~1 h, 5 workers, 1 112 SQD calls
    uv run python scripts/hardware_analysis.py --job db3ll2svf2bc73ctdesg --replot   # figure only

Writes results/hardware/analysis_<JOB>.json (+ .log) and results/hardware_vs_controls.png.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARMS = ["device", "uniform", "uniform_nmatched", "uniform_sector", "exc_matched", "hf_flip", "hf_flip_flat", "cisd",
        "fci_oracle", "hf_flip_load", "hf_flip_ccsd", "hf_mix", "hf_mix_ccsd"]
DESIGN = {   # per active space
    "16o": {"n_sub": 15000, "n_seed": 5, "k_reps": 3, "iter_reps": 3, "eqdim_reps": 5},
    "10o": {"n_sub": 7500, "n_seed": 10, "k_reps": 5, "iter_reps": 5, "eqdim_reps": 10},
}
KTRACE_ARMS = ["device", "uniform", "uniform_nmatched", "uniform_sector", "exc_matched", "hf_flip", "hf_flip_flat",
               "hf_flip_ccsd", "hf_mix", "hf_mix_ccsd"]
EQDIM_ARMS = ["device", "uniform", "uniform_nmatched", "exc_matched", "hf_flip", "hf_flip_flat", "hf_flip_ccsd", "hf_mix",
              "hf_mix_ccsd"]
ITER_ARMS = ["device", "uniform", "uniform_nmatched"]


# ------------------------------------------------------------------------------------------------ record -> samples
def device_samples(it: dict) -> tuple[np.ndarray, np.ndarray]:
    """(orb bits, anc bits) per shot from the record's joint counts (orb bits first, then anc, each qubit-ordered)."""
    n_orb = 2 * it["meta"]["norb"]
    keys = list(it["joint"])
    reps = [it["joint"][k] for k in keys]
    arr = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), -1) == ord("1")
    bits, anc = np.repeat(arr[:, :n_orb], reps, axis=0), np.repeat(arr[:, n_orb:], reps, axis=0)
    from sqd_chemistry.sqd import counts_to_bits
    ref = counts_to_bits(it["counts"], it["meta"]["norb"])          # the orb-register marginal must agree
    assert np.array_equal(np.unique(ref, axis=0, return_counts=True)[1], np.unique(bits, axis=0, return_counts=True)[1])
    return bits, anc


def hf_bits(norb: int, nocc: int = 5) -> np.ndarray:
    hf = np.zeros(2 * norb, dtype=bool)
    hf[:nocc] = True
    hf[norb:norb + nocc] = True
    return hf


def _random_k_of_n(rng, k: np.ndarray, n: int) -> np.ndarray:
    """Rows with exactly k[i] ones among n positions, positions uniformly random."""
    rank = np.argsort(np.argsort(rng.random((len(k), n)), axis=1), axis=1)
    return rank < np.asarray(k)[:, None]


def gen_nmatched(dev: np.ndarray, norb: int, n: int, rng) -> np.ndarray:
    rows = dev[rng.integers(len(dev), size=n)]
    na, nb = rows[:, :norb].sum(1), rows[:, norb:].sum(1)
    return np.concatenate([_random_k_of_n(rng, na, norb), _random_k_of_n(rng, nb, norb)], axis=1)


def gen_exc_matched(dev: np.ndarray, norb: int, n: int, rng, nocc: int = 5) -> np.ndarray:
    rows = dev[rng.integers(len(dev), size=n)]
    out = np.zeros((n, 2 * norb), dtype=bool)
    for off in (0, norb):
        holes = nocc - rows[:, off:off + nocc].sum(1)
        parts = rows[:, off + nocc:off + norb].sum(1)
        out[:, off:off + nocc] = ~_random_k_of_n(rng, holes, nocc)
        out[:, off + nocc:off + norb] = _random_k_of_n(rng, parts, norb - nocc)
    return out


def gen_hf_flip(p_flip: np.ndarray, norb: int, n: int, rng) -> np.ndarray:
    return hf_bits(norb)[None, :] ^ (rng.random((n, 2 * norb)) < p_flip[None, :])


def gen_hf_mix(f_hf: float, p_flip: np.ndarray, norb: int, n: int, rng) -> np.ndarray:
    out = gen_hf_flip(p_flip, norb, n, rng)
    out[rng.random(n) < f_hf] = hf_bits(norb)
    return out


def gen_from_dist(idx: np.ndarray, w: np.ndarray, nb_strings: int, norb: int, n: int, rng) -> np.ndarray:
    from sqd_chemistry.chem import ci_strings, strings_to_bits
    sa = ci_strings(norb, 5)
    pick = idx[rng.choice(len(idx), size=n, p=w)]
    ia, ib = np.divmod(pick, nb_strings)
    return strings_to_bits(sa[ia], sa[ib], norb)


def ci_dist(vec: np.ndarray, thresh: float = 1e-16) -> tuple[np.ndarray, np.ndarray]:
    p = (np.abs(np.asarray(vec)) ** 2).ravel()
    nz = np.flatnonzero(p > thresh)
    return nz.astype(np.int64), p[nz] / p[nz].sum()


# ------------------------------------------------------------------------------------------------ worker side
_W: dict = {}


def _bundle(path: str) -> dict:
    if path not in _W:
        z = np.load(path, allow_pickle=False)
        b = {k: z[k] for k in z.files if k != "fci_vec_path"}
        b["fci_vec_path"] = str(z["fci_vec_path"])
        from sqd_chemistry import analysis as A
        b["sysm"] = A.load_system(str(z["key"]), ROOT / "results")
        b["fci_vec"] = np.load(b["fci_vec_path"], mmap_mode="r") if b["fci_vec_path"] else None
        _W[path] = b
    return _W[path]


def make_samples(b: dict, arm: str, n: int, rng, block: np.ndarray | None = None) -> np.ndarray:
    norb = int(b["norb"])
    if arm in ("device", "device_clean", "device_flagged", "device_subset"):
        return b["dev"][block]
    if arm == "uniform":
        return rng.random((n, 2 * norb)) < 0.5
    if arm == "uniform_nmatched":
        return gen_nmatched(b["dev"], norb, n, rng)
    if arm == "uniform_sector":
        from sqd_chemistry.sqd import uniform_sector_bits
        return uniform_sector_bits(norb, (5, 5), n, rng)
    if arm == "exc_matched":
        return gen_exc_matched(b["dev"], norb, n, rng)
    if arm == "hf_flip":
        return gen_hf_flip(b["p_flip"], norb, n, rng)
    if arm == "hf_flip_flat":
        return gen_hf_flip(np.full(2 * norb, float(np.mean(b["p_flip"]))), norb, n, rng)
    if arm in ("hf_flip_load", "hf_flip_ccsd"):
        return gen_hf_flip(b["p_" + arm.split("_")[-1]], norb, n, rng)
    if arm == "hf_mix":
        return gen_hf_mix(float(b["f_hf"]), b["p_nonhf"], norb, n, rng)
    if arm == "hf_mix_ccsd":
        return gen_hf_mix(float(b["f_hf"]), b["p_ccsd_nonhf"], norb, n, rng)
    if arm in ("cisd", "fci_oracle", "lucj_ideal"):
        return gen_from_dist(b[f"{arm}_idx"], b[f"{arm}_w"], int(b["n_strings"]), norb, n, rng)
    raise ValueError(arm)


def subspace_weight(b: dict, sa: np.ndarray, sb: np.ndarray) -> float | None:
    """Exact-ground-state weight sum |c_ab|^2 over the SQD subspace strs_a x strs_b."""
    if b["fci_vec"] is None:
        return None
    from pyscf.fci import cistring
    norb = int(b["norb"])
    ia = cistring.strs2addr(norb, 5, np.asarray(sa, dtype=np.int64))
    ib = cistring.strs2addr(norb, 5, np.asarray(sb, dtype=np.int64))
    v = np.asarray(b["fci_vec"][np.ix_(np.sort(ia), np.sort(ib))])
    return float((np.abs(v) ** 2).sum())


def run_task(task: dict) -> dict:
    from sqd_chemistry import analysis as A, sqd
    b = _bundle(task["bundle"])
    rng = np.random.default_rng([task["base_seed"], task["tid_hash"], 4417])
    block = None if task.get("block") is None else np.asarray(task["block"], dtype=np.int64)
    bits = make_samples(b, task["arm"], task["n"], rng, block)
    cfg = A.sqd_config(task["space"], task["K"])
    cfg.max_iterations = task.get("max_iter", cfg.max_iterations)
    t0 = time.perf_counter()
    r = sqd.run_sqd(b["sysm"], bits, cfg, seed=task["sqd_seed"], keep_strings=True)
    sa, sbb = r.pop("ci_strs_a", None), r.pop("ci_strs_b", None)
    out = {k: task[k] for k in ("tid", "key", "cond", "arm", "K", "n", "rep", "sqd_seed")}
    out["max_iter"] = cfg.max_iterations
    sec = sqd.sector_stats(bits, int(b["norb"]), (5, 5))
    out.update({"energy": r.get("energy"), "error_mha": r.get("error_mha"), "dim": r.get("dim"),
                "n_iterations": r.get("n_iterations"), "trace_mha": [(t["energy"] - b["sysm"].e_fci) * 1000
                                                                     for t in r.get("trace", [])],
                "right_sector_fraction": sec["right_sector_fraction"], "n_unique_right_sector": sec["n_unique_right_sector"],
                "seconds": time.perf_counter() - t0, "failed": r.get("failed")})
    if sa is not None:
        out["fci_weight"] = subspace_weight(b, sa, sbb)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def summ(x) -> dict:
    from scipy import stats
    x = np.asarray([v for v in x if v is not None], dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0}
    d = {"n": n, "mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "values": x.round(4).tolist()}
    if n > 1:
        sd = float(x.std(ddof=1))
        h = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
        d.update({"sd": sd, "ci95": [d["mean"] - h, d["mean"] + h]})
    return d


def diff(a, b, n_perm: int = 20000, seed: int = 0) -> dict:
    """mean(a) - mean(b): Welch 95 % CI and a two-sided permutation p-value (exact when <= 20 000 splits)."""
    from itertools import combinations
    from scipy import stats
    a = np.asarray([v for v in a if v is not None], float)
    b = np.asarray([v for v in b if v is not None], float)
    if len(a) < 2 or len(b) < 2:
        return {"delta": float(a.mean() - b.mean()) if len(a) and len(b) else None}
    d = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1.0
    h = float(stats.t.ppf(0.975, df) * se)
    pool = np.concatenate([a, b])
    na = len(a)
    if math.comb(len(pool), na) <= n_perm:
        ds = [pool[list(c)].mean() - np.delete(pool, list(c)).mean() for c in combinations(range(len(pool)), na)]
    else:
        rng = np.random.default_rng(seed)
        ds = []
        for _ in range(n_perm):
            p = rng.permutation(pool)
            ds.append(p[:na].mean() - p[na:].mean())
    p = float(np.mean(np.abs(ds) >= abs(d) - 1e-12))
    return {"delta": d, "ci95": [d - h, d + h], "welch_df": float(df), "p_perm": p,
            "separated": bool(a.max() < b.min() or a.min() > b.max())}


def two_prop(k1, n1, k2, n2) -> dict:
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"p1": p1, "p2": p2, "delta": p1 - p2, "ci95": [p1 - p2 - 1.96 * se, p1 - p2 + 1.96 * se]}


# ------------------------------------------------------------------------------------------------ main-side prep
def excitation_level(bits: np.ndarray, norb: int, nocc: int = 5) -> np.ndarray:
    return (nocc - bits[:, :nocc].sum(1)) + (nocc - bits[:, norb:norb + nocc].sum(1))


def bits_to_strs(bits: np.ndarray, norb: int) -> tuple[np.ndarray, np.ndarray]:
    w = (1 << np.arange(norb, dtype=np.int64))
    return bits[:, :norb].astype(np.int64) @ w, bits[:, norb:].astype(np.int64) @ w


def support_stats(bits: np.ndarray, norb: int, fci_vec, K: int, top_dets: np.ndarray) -> dict:
    """What the right-sector samples cover of the exact ground state (no SQD involved)."""
    from pyscf.fci import cistring
    from sqd_chemistry.sqd import sector_stats
    sec = sector_stats(bits, norb, (5, 5))
    ok = (bits[:, :norb].sum(1) == 5) & (bits[:, norb:].sum(1) == 5)
    rs = bits[ok]
    out = {"right_sector_fraction": sec["right_sector_fraction"], "right_sector_se": sec["right_sector_se"],
           "n_right_sector": int(ok.sum()), "n_unique_right_sector": sec["n_unique_right_sector"],
           "n_electrons_mean": sec["n_electrons_mean"]}
    if not len(rs):
        return out
    hf = hf_bits(norb)
    out["hf_fraction_all"] = float((bits == hf).all(1).mean())
    out["hf_fraction_in_sector"] = float((rs == hf).all(1).mean())
    lv = excitation_level(rs, norb)
    out["excitation_level_hist"] = {int(k): float((lv == k).mean()) for k in range(0, 11) if (lv == k).any()}
    sa, sb = bits_to_strs(rs, norb)
    ia = cistring.strs2addr(norb, 5, sa)
    ib = cistring.strs2addr(norb, 5, sb)
    nstr = cistring.num_strings(norb, 5)
    flat = np.unique(ia * nstr + ib)
    if fci_vec is not None:
        fv = fci_vec.reshape(-1)
        out["fci_weight_distinct_dets"] = float((np.abs(np.asarray(fv[flat])) ** 2).sum())
        out["top_dets_found"] = {str(len(top_dets[:m])): int(np.isin(top_dets[:m], flat).sum()) for m in (10, 100, 1000)}
        # FCI weight of the product space of the K most frequent single-spin strings (alpha and beta merged)
        allstr = np.concatenate([sa, sb])
        u, c = np.unique(allstr, return_counts=True)
        top = np.sort(u[np.argsort(c)[::-1][:K]])
        it = cistring.strs2addr(norb, 5, top)
        it.sort()
        vm = fci_vec if fci_vec.ndim == 2 else fci_vec.reshape(nstr, nstr)
        out["fci_weight_topK_product"] = float((np.abs(np.asarray(vm[np.ix_(it, it)])) ** 2).sum())
        out["topK"] = int(len(top))
    return out


def occupations(vec: np.ndarray, norb: int) -> np.ndarray:
    """Spin-orbital occupations <n_p> (alpha 0..norb-1, beta norb..2norb-1) of an FCI-shaped vector."""
    from sqd_chemistry.chem import ci_strings
    sa = ci_strings(norb, 5)
    occ = ((sa[:, None] >> np.arange(norb)[None, :]) & 1).astype(float)
    p = np.abs(np.asarray(vec).reshape(len(sa), len(sa))) ** 2
    return np.concatenate([p.sum(1) @ occ, p.sum(0) @ occ])


def gate_load(op, sysm) -> np.ndarray:
    """Logical two-qubit gates (Givens xx_plus_yy + controlled phases) acting on each spin-orbital qubit."""
    from sqd_chemistry import lucj
    cen = lucj.gate_census(lucj.decomposed_circuit(op, sysm.norb, sysm.nelec))
    load = np.zeros(2 * sysm.norb)
    for kind in ("xx_plus_yy", "cp"):
        for (a, b), c in cen[kind].items():
            load[a] += c
            load[b] += c
    return load


def ccsd_dn(sysm) -> np.ndarray:
    """|<n_q>_CCSD - n_q^HF| per spin-orbital from the CCSD (relaxed-lambda) 1-RDM in the same active space."""
    from pyscf import cc as pcc
    from sqd_chemistry.chem import run_rhf
    mf = run_rhf(sysm.R)
    nmo = mf.mo_coeff.shape[1]
    mycc = pcc.CCSD(mf, frozen=[i for i in range(nmo) if i not in sysm.active])
    mycc.conv_tol = 1e-9
    mycc.max_cycle = 200
    mycc.kernel()
    d = np.diag(mycc.make_rdm1())[sysm.active] / 2
    dn = np.abs(d - (np.arange(sysm.norb) < 5))
    return np.concatenate([dn, dn])


def fitted_rates(x: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, dict]:
    """p_q ~ a + b x_q, least squares over the 2N qubits, clipped to [1e-3, 0.5]: the per-qubit shape x is classical,
    only the offset and the scale (2 numbers) come from the device."""
    A = np.vstack([np.ones_like(x), x]).T
    coef = np.linalg.lstsq(A, p, rcond=None)[0]
    fit = A @ coef
    r2 = 1 - float(((p - fit) ** 2).sum() / ((p - p.mean()) ** 2).sum())
    return np.clip(fit, 1e-3, 0.5), {"a": float(coef[0]), "b": float(coef[1]), "r2": r2}


def flip_rate_origin(p_flip: np.ndarray, op, sysm, fci_vec, lvec, load=None, dn_cc=None) -> dict:
    """Where does the device's per-qubit flip-rate pattern come from? Spearman correlation with the number of logical
    two-qubit gates on each spin-orbital qubit (circuit load), with the exact ground state's |<n_p> - n_p^HF| (chemistry)
    and with the noiseless submitted LUCJ state's |<n_p> - n_p^HF|."""
    from scipy.stats import spearmanr
    norb = sysm.norb
    load = gate_load(op, sysm) if load is None else load
    hf = hf_bits(norb).astype(float)
    dn_fci = np.abs(occupations(fci_vec, norb) - hf)
    dn_lucj = np.abs(occupations(lvec, norb) - hf)
    out = {"gate_load": load.tolist(), "fci_dn": dn_fci.round(5).tolist(), "lucj_dn": dn_lucj.round(6).tolist()}
    cands = [("gate_load", load), ("fci_dn", dn_fci), ("lucj_dn", dn_lucj)]
    if dn_cc is not None:
        out["ccsd_dn"] = dn_cc.round(5).tolist()
        cands.append(("ccsd_dn", dn_cc))
    for nm, x in cands:
        r = spearmanr(p_flip, x)
        out[f"spearman_{nm}"] = {"rho": float(r.statistic), "p": float(r.pvalue)}
    return out


def fci_excitation_weights(vec: np.ndarray, norb: int) -> dict:
    from sqd_chemistry.chem import ci_strings
    sa = ci_strings(norb, 5)
    holes = 5 - np.array([bin(int(s) & 0b11111).count("1") for s in sa])
    lv = holes[:, None] + holes[None, :]
    p = np.abs(np.asarray(vec).reshape(len(sa), len(sa))) ** 2
    return {int(k): float(p[lv == k].sum()) for k in range(0, 11) if p[lv == k].sum() > 1e-12}


def prepare(args, rec: dict, scratch: Path, log) -> dict:
    """Per system: device bits, the classical distributions and the support diagnostics; a bundle file per system for
    the workers."""
    from sqd_chemistry import analysis as A, circuits as C, lucj
    from sqd_chemistry.chem import build_system
    from sqd_chemistry.sqd import uniform_bits, uniform_sector_bits
    prep = {}
    for i, it in enumerate(rec["items"]):
        key = it["meta"]["system"]
        if args.systems and key not in args.systems:
            continue
        t0 = time.perf_counter()
        R, space = C.SYSTEMS[key]
        sysm = build_system(R, space, cisd=True)
        norb = sysm.norb
        if space == "16o":
            sysm.e_fci = A.fci_16o(sysm, ROOT / "results", compute=False)[0]
            vpath = ROOT / "results" / f"fci_vec_{sysm.label}.npy"
            if not vpath.exists():
                raise SystemExit(f"{vpath} missing: run scripts/fci_reference.py --save-vec first")
            fci_vec = np.load(vpath, mmap_mode="r")
        else:
            vpath = scratch / f"fci_vec_{sysm.label}.npy"
            np.save(vpath, sysm.fci_vec)
            fci_vec = sysm.fci_vec
        dev, anc = device_samples(it)
        flag = anc.any(1)
        hf = hf_bits(norb)
        p_flip = (dev != hf[None, :]).mean(0)
        pairs = [tuple(p) for p in it["meta"]["pairs_ab"]]
        op = lucj.lucj_operator(sysm.t2, sysm.t1, norb, it["meta"]["n_reps"], pairs)
        lvec = lucj.lucj_state(op, norb, sysm.nelec)
        E_l = lucj.energy(lvec, sysm.h1, sysm.h2, sysm.ecore, norb, sysm.nelec)
        l_idx, l_w = ci_dist(lvec, 1e-10)
        c_idx, c_w = ci_dist(sysm.cisd_vec)
        f_idx, f_w = ci_dist(np.asarray(fci_vec))
        n_str = int(math.comb(norb, 5))
        load, dn_cc = gate_load(op, sysm), ccsd_dn(sysm)
        (p_load, fit_load), (p_ccsd, fit_ccsd) = fitted_rates(load, p_flip), fitted_rates(dn_cc, p_flip)
        is_hf = (dev == hf[None, :]).all(1)
        f_hf = float(is_hf.mean())
        p_nonhf = (dev[~is_hf] != hf[None, :]).mean(0)
        p_ccsd_nonhf, fit_ccsd_nonhf = fitted_rates(dn_cc, p_nonhf)
        bundle = scratch / f"bundle_{key}.npz"
        np.savez(bundle, key=key, norb=norb, n_strings=n_str, dev=dev, flag=flag, p_flip=p_flip, p_load=p_load,
                 p_ccsd=p_ccsd, f_hf=f_hf, p_nonhf=p_nonhf, p_ccsd_nonhf=p_ccsd_nonhf,
                 cisd_idx=c_idx, cisd_w=c_w, fci_oracle_idx=f_idx, fci_oracle_w=f_w, lucj_ideal_idx=l_idx,
                 lucj_ideal_w=l_w, fci_vec_path=str(vpath))
        K = A.SQD_SETTINGS[space]["K_headline"]
        fv = np.asarray(fci_vec).reshape(-1)
        top = np.argpartition(-np.abs(fv), 1000)[:1000]
        top = top[np.argsort(-np.abs(fv[top]))]
        fci_lv = fci_excitation_weights(fci_vec, norb)
        rng = np.random.default_rng([args.seed, i, 4430])
        n = len(dev)
        sup_sets = {"device": dev, "device_clean": dev[~flag], "device_flagged": dev[flag],
                    "uniform": uniform_bits(norb, n, rng), "uniform_nmatched": gen_nmatched(dev, norb, n, rng),
                    "uniform_sector": uniform_sector_bits(norb, (5, 5), n, rng),
                    "exc_matched": gen_exc_matched(dev, norb, n, rng), "hf_flip": gen_hf_flip(p_flip, norb, n, rng),
                    "hf_flip_flat": gen_hf_flip(np.full(2 * norb, p_flip.mean()), norb, n, rng),
                    "cisd": gen_from_dist(c_idx, c_w, n_str, norb, n, rng),
                    "fci_oracle": gen_from_dist(f_idx, f_w, n_str, norb, n, rng),
                    "lucj_ideal": gen_from_dist(l_idx, l_w, n_str, norb, n, rng)}
        sup_sets["hf_flip_load"] = gen_hf_flip(p_load, norb, n, rng)
        sup_sets["hf_flip_ccsd"] = gen_hf_flip(p_ccsd, norb, n, rng)
        sup_sets["hf_mix"] = gen_hf_mix(f_hf, p_nonhf, norb, n, rng)
        sup_sets["hf_mix_ccsd"] = gen_hf_mix(f_hf, p_ccsd_nonhf, norb, n, rng)
        support = {nm: support_stats(bb, norb, fci_vec, K, top) for nm, bb in sup_sets.items()}
        nf, nc = int(flag.sum()), int((~flag).sum())
        ok = (dev[:, :norb].sum(1) == 5) & (dev[:, norb:].sum(1) == 5)
        prep[key] = {
            "label": it["label"], "space": space, "norb": norb, "index": i, "bundle": str(bundle), "shots": n,
            "n_clean": nc, "n_flagged": nf, "pairs_ab": [list(p) for p in pairs],
            "physical_qubits": it["physical_qubits"], "n_2q_isa": it["n_2q"], "depth_2q": it["depth_2q"],
            "e_fci": sysm.e_fci, "referees_err_mha": {k: (v - sysm.e_fci) * 1000 for k, v in
                                                      (("HF", sysm.e_hf), ("CCSD", sysm.e_ccsd), ("CCSD(T)", sysm.e_ccsd_t),
                                                       ("CISD", sysm.e_cisd))},
            "lucj_submitted": {"pairs_ab": [list(p) for p in pairs], "error_mha": (E_l - sysm.e_fci) * 1000,
                               "p_hf": float(np.abs(lvec.reshape(-1)[0]) ** 2), "n_det_p_gt_1e-6": int((l_w > 1e-6).sum()),
                               "weight_below_1e-10_dropped": float(1 - (np.abs(lvec.reshape(-1)[l_idx]) ** 2).sum())},
            "p_flip_alpha": p_flip[:norb].round(4).tolist(), "p_flip_beta": p_flip[norb:].round(4).tolist(),
            "p_flip_mean": float(p_flip.mean()),
            "flip_rate_origin": flip_rate_origin(p_flip, op, sysm, fci_vec, lvec, load, dn_cc),
            "p_flip_load": p_load.round(4).tolist(), "p_flip_ccsd": p_ccsd.round(4).tolist(),
            "rate_fits": {"load": fit_load, "ccsd": fit_ccsd, "ccsd_nonhf": fit_ccsd_nonhf}, "f_hf": f_hf,
            "ancilla_rate_per_bridge": dict(zip([str(p[0]) for p in pairs], anc.mean(0).round(5).tolist())),
            "flag_vs_sector": two_prop(int((ok & ~flag).sum()), nc, int((ok & flag).sum()), nf),
            "support": support, "fci_excitation_level": fci_lv, "fci_top_weight": {str(m): float((np.abs(fv[top[:m]]) ** 2).sum()) for m in (10, 100, 1000)},
            "prep_seconds": time.perf_counter() - t0}
        log(f"[prep] {key}: {n} shots, right sector {support['device']['right_sector_fraction']:.4f}, flag {nf / n:.4f}, "
            f"LUCJ(submitted) {prep[key]['lucj_submitted']['error_mha']:.1f} mHa p_HF {prep[key]['lucj_submitted']['p_hf']:.4f}"
            f" ({prep[key]['prep_seconds']:.0f} s)")
        for nm, s in support.items():
            log(f"    {nm:16s} rs {s['right_sector_fraction']:.4f} HF|rs {s.get('hf_fraction_in_sector', float('nan')):.3f} "
                f"W_det {s.get('fci_weight_distinct_dets', float('nan')):.4f} W_topK {s.get('fci_weight_topK_product', float('nan')):.4f} "
                f"top100 {s.get('top_dets_found', {}).get('100')}")
        del sysm, lvec
    return prep


def build_tasks(args, rec: dict, prep: dict, phase: int, eq_K: dict | None = None) -> list[dict]:
    from sqd_chemistry import analysis as A
    tasks = []

    def add(key, cond, arm, K, n, rep, block=None, max_iter=None):
        p = prep[key]
        tid = f"{key}|{cond}|{arm}|K{K}|n{n}|it{max_iter or 5}|r{rep}"
        h = zlib.crc32(tid.encode())
        t = {"tid": tid, "tid_hash": h, "key": key, "cond": cond, "arm": arm, "K": K, "n": n, "rep": rep,
             "space": p["space"], "bundle": p["bundle"], "base_seed": args.seed, "sqd_seed": int(h % (2**31)),
             "block": None if block is None else [int(x) for x in block]}
        if max_iter:
            t["max_iter"] = max_iter
        tasks.append(t)

    for key, p in prep.items():
        st, d = A.SQD_SETTINGS[p["space"]], DESIGN[p["space"]]
        Kh, n_all, n_sub = st["K_headline"], p["shots"], d["n_sub"]
        z = np.load(p["bundle"])
        flag = z["flag"]
        rng = np.random.default_rng([args.seed, p["index"], 4402])
        if phase == 1:
            # the record's own call, same samples and seed
            seed = args.seed * 1000 + 44 + p["index"]
            t = {"tid": f"{key}|reproduce|device|K{Kh}", "tid_hash": 0, "key": key, "cond": "reproduce", "arm": "device",
                 "K": Kh, "n": n_all, "rep": 0, "space": p["space"], "bundle": p["bundle"], "base_seed": args.seed,
                 "sqd_seed": seed + Kh, "block": None}
            t["block"] = list(range(n_all))
            tasks.append(t)
            perm = rng.permutation(n_all)
            m = n_all // n_sub
            for b in range(m):
                add(key, "disjoint", "device", Kh, n_sub, b, perm[b * n_sub:(b + 1) * n_sub])
            for arm in ARMS[1:]:
                for r in range(m):
                    add(key, "disjoint", arm, Kh, n_sub, r)
            for nm, mask in (("device_clean", ~flag), ("device_flagged", flag)):
                idx = rng.permutation(np.flatnonzero(mask))
                for b in range(len(idx) // n_sub):
                    add(key, "disjoint", nm, Kh, n_sub, b, idx[b * n_sub:(b + 1) * n_sub])
            for r in range(d["n_seed"]):
                add(key, "full", "device", Kh, n_all, r, np.arange(n_all))
                for arm in ARMS[1:]:
                    add(key, "full", arm, Kh, n_all, r)
            for r in range(3):
                add(key, "full", "lucj_ideal", Kh, n_all, r)
            clean = np.flatnonzero(~flag)
            for r in range(d["n_seed"]):
                add(key, "flag", "device_clean", Kh, len(clean), r, clean)
                add(key, "flag", "device_subset", Kh, len(clean), r, np.sort(rng.choice(n_all, len(clean), replace=False)))
            for K in st["K_grid"]:
                if K == Kh:
                    continue
                for r in range(d["k_reps"]):
                    for arm in KTRACE_ARMS:
                        add(key, "ktrace", arm, K, n_all, r, np.arange(n_all) if arm == "device" else None)
            for r in range(d["iter_reps"]):
                for arm in ITER_ARMS:
                    add(key, "iter10", arm, Kh, n_all, r, np.arange(n_all) if arm == "device" else None, max_iter=10)
        else:
            for ref, K in (eq_K or {}).get(key, {}).items():
                for r in range(d["eqdim_reps"]):
                    for arm in EQDIM_ARMS:
                        add(key, f"eqdim_{ref}", arm, K, n_all, r, np.arange(n_all) if arm == "device" else None)
    # longest first
    tasks.sort(key=lambda t: -(t["K"] ** 2 * (2 if t.get("max_iter") else 1) * (3 if t["space"] == "16o" else 1)))
    return tasks


def run_pool(tasks, workers, cache: Path | None, log) -> list[dict]:
    done = {}
    if cache and cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["tid"]] = r
    todo = [t for t in tasks if t["tid"] not in done]
    log(f"[pool] {len(tasks)} tasks, {len(tasks) - len(todo)} cached, {len(todo)} to run on {workers} workers")
    t0 = time.perf_counter()
    if todo:
        fh = open(cache, "a") if cache else None
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_task, t): t for t in todo}
            for k, f in enumerate(as_completed(futs), 1):
                r = f.result()
                done[r["tid"]] = r
                if fh:
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                if k % 10 == 0 or k == len(todo):
                    log(f"[pool] {k}/{len(todo)} done ({time.perf_counter() - t0:.0f} s); last {r['tid']}: "
                        f"{r['error_mha'] if r['error_mha'] is None else round(r['error_mha'], 2)} mHa dim {r['dim']}")
        if fh:
            fh.close()
    return [done[t["tid"]] for t in tasks]


def aggregate(prep: dict, runs: list[dict], rec: dict) -> dict:
    out = {}
    by = {}
    for r in runs:
        by.setdefault((r["key"], r["cond"], r["arm"], r["K"], r.get("max_iter", 5)), []).append(r)
    for key, p in prep.items():
        rows = {}
        for (k, cond, arm, K, mi), rs in sorted(by.items(), key=lambda kv: str(kv[0])):
            if k != key:
                continue
            nm = f"{cond}|{arm}|K{K}" + ("" if mi == 5 else f"|it{mi}")
            rows[nm] = {"cond": cond, "arm": arm, "K": K, "max_iter": mi, "n_shots": rs[0]["n"],
                        "error_mha": summ([x["error_mha"] for x in rs]), "dim": summ([x["dim"] for x in rs]),
                        "n_iterations": summ([x["n_iterations"] for x in rs]),
                        "fci_weight": summ([x.get("fci_weight") for x in rs]),
                        "right_sector_fraction": summ([x["right_sector_fraction"] for x in rs]),
                        "n_failed": int(sum(x["error_mha"] is None for x in rs)),
                        "traces_mha": [x["trace_mha"] for x in rs]}
        comp = {}

        def vals(nm):
            return [x for x in rows.get(nm, {}).get("error_mha", {}).get("values", [])]

        Kh = max(int(x["K"]) for x in rows.values() if x["cond"] == "full")
        for cond in ("disjoint", "full"):
            dv = vals(f"{cond}|device|K{Kh}")
            for arm in ARMS[1:] + (["lucj_ideal"] if cond == "full" else []):
                cv = vals(f"{cond}|{arm}|K{Kh}")
                if dv and cv:
                    comp[f"{cond}: device - {arm}"] = diff(dv, cv)
        for nm in ("device_clean", "device_flagged"):
            if vals(f"disjoint|{nm}|K{Kh}"):
                comp[f"disjoint: {nm} - device"] = diff(vals(f"disjoint|{nm}|K{Kh}"), vals(f"disjoint|device|K{Kh}"))
        if vals(f"flag|device_clean|K{Kh}"):
            comp["flag: clean - random subset of same size"] = diff(vals(f"flag|device_clean|K{Kh}"),
                                                                    vals(f"flag|device_subset|K{Kh}"))
        for nm, x in rows.items():
            if x["cond"] in ("ktrace", "iter10") or x["cond"].startswith("eqdim"):
                if x["arm"] != "device":
                    tag = nm.replace(f"|{x['arm']}|", "|device|")
                    if tag in rows:
                        comp[f"{x['cond']} K{x['K']}" + ("" if x["max_iter"] == 5 else f" it{x['max_iter']}")
                             + f": device - {x['arm']}"] = diff(vals(tag), vals(nm))
        rp = [r for r in runs if r["key"] == key and r["cond"] == "reproduce"]
        recrow = rec["metrics"]["per_circuit"][p["label"]]
        reproduce = None
        if rp:
            e_rec = recrow["device"]["per_K"][str(rp[0]["K"])]["energy"]
            reproduce = {"K": rp[0]["K"], "seed": rp[0]["sqd_seed"], "energy_offline": rp[0]["energy"],
                         "energy_record": e_rec, "abs_diff_ha": abs(rp[0]["energy"] - e_rec)}
        out[key] = {**{k: v for k, v in p.items() if k not in ("bundle",)}, "rows": rows, "comparisons": comp,
                    "reproduce_record": reproduce}
    return out


def selected_ci_extra(prep: dict, log) -> dict:
    """pyscf selected CI at cutoffs that bracket the device's subspace dimension (K_headline^2)."""
    from sqd_chemistry import circuits as C
    from sqd_chemistry.chem import build_system, selected_ci_curve
    from sqd_chemistry import analysis as A
    out = {}
    cuts = {"16o": (2e-3, 1.5e-3, 1e-3), "10o": (3e-3, 2e-3, 1e-3)}
    for key, p in prep.items():
        R, space = C.SYSTEMS[key]
        s = build_system(R, space, cisd=False)
        if space == "16o":
            s.e_fci = A.fci_16o(s, ROOT / "results", compute=False)[0]
        out[key] = selected_ci_curve(s, cuts[space])
        log(f"[sci] {key}: " + ", ".join(f"{r['cutoff']:g}: {r['dim']} -> {r['error_mha']:.2f} mHa ({r['seconds']:.1f} s)"
                                          for r in out[key]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", default="db3ll2svf2bc73ctdesg")
    ap.add_argument("--backend", default="ibm_fez")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", default=None, help="bundle/cache directory (default results/hardware/.analysis_tmp)")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    hw = ROOT / "results" / "hardware"
    out_json = hw / f"analysis_{args.job}.json"
    if args.replot:
        plot(json.loads(out_json.read_text()), ROOT / "results")
        return
    scratch = Path(args.scratch) if args.scratch else hw / ".analysis_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    logf = open(hw / f"analysis_{args.job}.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.perf_counter()
    rec = json.loads((hw / f"exp44-sqd-lucj_{args.backend}_{args.job}.json").read_text())
    log(f"[exp44-analysis] record {args.backend} {args.job}, {rec['timestamp']}, QPU {rec['quantum_seconds']} s")
    prep = prepare(args, rec, scratch, log)
    sci = selected_ci_extra(prep, log)
    cache = scratch / "runs.jsonl"
    runs = run_pool(build_tasks(args, rec, prep, 1), args.workers, cache, log)
    eq_K = {}
    for key, p in prep.items():
        eq_K[key] = {}
        for ref in ("cisd", "fci_oracle"):
            dims = [r["dim"] for r in runs if r["key"] == key and r["cond"] == "full" and r["arm"] == ref]
            k = int(round(math.sqrt(float(np.median(dims)))))
            from sqd_chemistry import analysis as A
            if k < A.SQD_SETTINGS[p["space"]]["K_headline"]:
                eq_K[key][ref] = k
        log(f"[eqdim] {key}: K matched to {eq_K[key]}")
    runs += run_pool(build_tasks(args, rec, prep, 2, eq_K), args.workers, cache, log)
    res = {"record": f"results/hardware/exp44-sqd-lucj_{args.backend}_{args.job}.json", "job": args.job,
           "backend": args.backend, "seed": args.seed, "design": DESIGN, "arms": ARMS,
           "sqd_settings": None, "eq_K": eq_K, "selected_ci_bracket": sci, "systems": aggregate(prep, runs, rec),
           "wall_s": time.perf_counter() - t0}
    from sqd_chemistry import analysis as A
    res["sqd_settings"] = A.SQD_SETTINGS
    out_json.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"[exp44-analysis] wrote {out_json} ({res['wall_s']:.0f} s)")
    report(res, log)
    plot(res, ROOT / "results")


def report(res: dict, log):
    for key, s in res["systems"].items():
        log(f"== {key} ({s['label']})  reproduce: {s['reproduce_record']}")
        for nm, x in s["rows"].items():
            e = x["error_mha"]
            log(f"   {nm:42s} n={x['n_shots']:6d} err {e.get('mean', float('nan')):7.2f} "
                f"[{e.get('ci95', [float('nan')] * 2)[0]:7.2f}, {e.get('ci95', [float('nan')] * 2)[1]:7.2f}] "
                f"min-max {e.get('min', float('nan')):.2f}-{e.get('max', float('nan')):.2f} dim {x['dim'].get('mean')} "
                f"it {x['n_iterations'].get('mean')} W {x['fci_weight'].get('mean')}")
        for nm, c in s["comparisons"].items():
            log(f"   {nm:52s} {c}")


def plot(res: dict, out: Path):
    """Control ladder at the headline K: SQD error of every arm, equal shots (disjoint blocks) and all shots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(res["systems"])
    arms = ["device", "device_clean", "uniform", "uniform_nmatched", "uniform_sector", "exc_matched", "hf_flip_flat",
            "hf_flip_load", "hf_flip_ccsd", "hf_flip", "hf_mix_ccsd", "hf_mix", "cisd", "fci_oracle", "lucj_ideal"]
    fig, axes = plt.subplots(1, len(keys), figsize=(5.0 * len(keys), 1.4 + 0.32 * len(arms)), squeeze=False)
    colors = {"disjoint": "C0", "full": "C3"}
    for ax, key in zip(axes[0], keys):
        s = res["systems"][key]
        Kh = max(x["K"] for x in s["rows"].values() if x["cond"] == "full")
        for j, cond in enumerate(("disjoint", "full")):
            for i, arm in enumerate(arms):
                x = s["rows"].get(f"{cond}|{arm}|K{Kh}")
                if not x or not x["error_mha"].get("n"):
                    continue
                e = x["error_mha"]
                y = i + (j - 0.5) * 0.3
                lo, hi = e.get("ci95", [e["mean"], e["mean"]])
                lo = lo if lo > 0 else e["min"]          # log axis: a t-interval reaching below 0 is cut at the minimum
                ax.errorbar([e["mean"]], [y], xerr=[[e["mean"] - lo], [hi - e["mean"]]], fmt="o", color=colors[cond],
                            capsize=3, ms=5, label=(f"{x['n_shots']} shots, {e['n']} reps" if i == 0 else None))
                ax.plot(e["values"], [y] * len(e["values"]), "|", color=colors[cond], alpha=0.5)
        ref = s["referees_err_mha"]
        ax.axvline(ref["CCSD(T)"], color="gray", ls=":", lw=1, label="CCSD(T)")
        sci = [r for r in res["selected_ci_bracket"].get(key, []) if r.get("error_mha") is not None]
        if sci:
            best = min(sci, key=lambda r: abs(r["dim"] - Kh ** 2))
            ax.axvline(best["error_mha"], color="C4", ls="-.", lw=1, label=f"pyscf SCI ({best['dim']} dets)")
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms, fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel(f"SQD E - E_FCI (mHa) at K = {Kh}")
        ax.axhspan(-0.5, 0.5, color="m", alpha=0.08)
        ax.set_title(f"{key}: {res['backend']} vs controls (K = {Kh})", fontsize=10)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "hardware_vs_controls.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
