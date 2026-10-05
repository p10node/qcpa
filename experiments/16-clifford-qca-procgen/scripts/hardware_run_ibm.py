"""Experiment 16 on IBM Quantum hardware: a 1-D Clifford QCA on the longest SWAP-free path of a heavy-hex Heron,
scored cell by cell against Stim's exact stabilizer prediction (qcore.hwjob batch harness; see scripts/HARDWARE.md).

What runs
    The longest simple path in the backend coupling map (branch-and-bound DFS, deterministic expansion budget;
    129 qubits on a 156-qubit Heron r2, not proven maximal) carries a line of L cells, cell i = path qubit i.
    Circuits are written directly on those physical qubits (a backend.num_qubits-wide QuantumCircuit with ONE
    classical register, bit i = cell i), so the transpiler needs no SWAP; qcore.hwjob refuses to run if it would.
    L ∈ {longest path, centred half of it} × QCA steps T ∈ {1, 2, 4, 8} (8 forward circuits) plus a Clifford echo
    control on the longest path, T steps then the exact inverse T steps (4 circuits): 12 × 4 000 shots ≈ 17 QPU s.
    All circuits share one layout (meta layout_group), so the L/2 line sits on the middle of the L line.

The automaton (reused from src/qca_procgen/qca.py)
    Partitioned (Margolus) QCA, the same as README §2.1 but on an open line instead of a ring, because a heavy-hex
    path has no closing edge: one step = the two-cell gate U on pairs (0,1)(2,3)…, then U on (1,2)(3,4)…; an end
    cell without a partner idles in that layer. U is experiment 16's default `rand_clifford` rule at --rule-seed 7,
    U(a,b) = (SX_a ⊗ S†_b) · CZ_ab · (SX_a ⊗ S†_b), built by qca_procgen.qca.apply_pair. Why this rule:
      * one native CZ per pair: (L-1)·T CZ per circuit, 2q depth 2T, nothing for the compiler to route;
      * its Z readout is quantised with BOTH kinds of cells (README §2.4): deterministic cells (P(1) ∈ {0,1}: the
        period-2 stripe background plus the light cone of the X pixels) and P = ½ cells (the light cones of the H
        pixels, see below) with exactly locked pairs, ⟨Z_i Z_j⟩ = ±1 — experiment 16's "structured stochastic" regime;
      * its deterministic cells are deterministic only by interference: complete Z-dephasing during the CZs drops
        the deterministic fraction from 0.84-0.94 to 0.01 (Stim check at L = 129, T = 1-8). `cx_s` is immune to the
        same dephasing (CX and S map Z errors to Z errors), so its Z readout would be a weaker test; `cz_h` and an
        "H on every cell + CZ brickwork" rule give P = ½ on every cell (deterministic fraction 0.00-0.02), which no
        amount of noise can change — useless as a hardware test.
The seed ("pixel" pattern; identical in Stim and on the device)
    |0…0⟩ with X on cells round(0.25(L-1)), round(0.5(L-1)) and the cell after it, and H on cells round(f(L-1)),
    f ∈ {1/8, 3/8, 5/8, 7/8} (moved to a free neighbour if they collide with an X pixel). The H pixels are needed: an
    X-only seed changes only stabilizer signs, so WHICH cells are deterministic is seed-independent and, for a
    translation-invariant rule on the |0…0⟩ vacuum, homogeneous — we checked every word of experiment 16's
    5 184-word rule family and all 576 sublattice "1q Clifford + CZ brickwork" rules at L = 64: none gives a stable
    mix of deterministic and random cells. --h-pixels 0 runs the X-only version (all cells deterministic).
Echo control
    prep · U^T · barrier · U^-T · barrier · H on the H pixels: identity on the seed, so the exact output is the X-pixel
    pattern in every cell, whatever the automaton did. Barriers stop the compiler from cancelling U^-T U^T. The final
    H turns the |+⟩ pixels back into |0⟩, so dephasing of the entangled light cones mid-circuit shows up as error.
    Its decay with depth 2T gives the device's polarisation loss per QCA step independently of the pattern.

Metrics (analyse; SEs = std of a shot bootstrap, --n-boot replicas)
    per circuit: mean |P_dev(1) - P_exact(1)| over all / deterministic / random cells; the fraction of deterministic
    cells the device reproduces with probability ≥ 0.9 and their mean P(correct); nearest-neighbour ⟨Z_i Z_i+1⟩
    error (all bonds and the exactly locked random-random bonds) and the plug-in NN mutual-information error (exact
    MI ∈ {0, 1} bit); the locked-pair correlator sign·⟨Z_i Z_j⟩ for all locked pairs at distance ≤ 4 (exact 1).
    Every metric is also computed on --shots ideal Stim samples ("floor"): what a perfect device scores with finite
    shots. Fits: polarisation 2P(correct)-1 of deterministic cells vs T (forward) and vs 2T (echo) → loss per step.
    Stim cost: ms to compute the exact marginals + NN correlators for every circuit, and for the same automaton at
    L up to --stim-sizes (default 16 384 cells): the reference is exactly computable at any size (Gottesman-Knill).
Local rehearsal
    Noisy Aer cannot simulate the 129-qubit line, so a fake-backend --submit needs --max-path ≤ 20 (10 recommended:
    L = 10 and 5 both run as density matrices; mixing density-matrix and state-vector circuits in one Aer batch
    returns all-zero counts for the former, so the script refuses such length sets on fake backends).

    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez     # dry run
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --backend fake:fez --max-path 10 --submit
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit --no-wait     # real device
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --job <JOB_ID>         # analyse later
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import stim
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qcore import Circuit
from qcore.hwjob import Item, run_cli
from qcore.providers.aer import to_qiskit
from qca_procgen.qca import RULES, apply_pair, random_clifford_word

NAME = "exp16-clifford-qca"
LOCK_R = 4                                   # locked pairs are searched up to this distance
_STIM = {"x": "X", "y": "Y", "z": "Z", "h": "H", "s": "S", "sdg": "S_DAG", "sx": "SQRT_X", "sxdg": "SQRT_X_DAG",
         "cx": "CX", "cz": "CZ", "cy": "CY", "swap": "SWAP", "id": None, "barrier": None}


# ----------------------------------------------------------------------------- path
def longest_path(G: nx.Graph, max_expansions: int = 50_000) -> tuple[list[int], int, bool]:
    """Longest simple path by branch-and-bound DFS (bound = path length + size of the unvisited component reachable
    from the end; Warnsdorff order: neighbours with fewest free onward edges first). Deterministic: the budget is a
    node-expansion count, not wall time. Returns (path, expansions, exhausted) — exhausted=True proves optimality."""
    best: list[int] = []
    n_exp = 0

    def reach(v, seen):
        st, vis = [v], {v}
        while st:
            for w in G.neighbors(st.pop()):
                if w not in seen and w not in vis:
                    vis.add(w)
                    st.append(w)
        return len(vis) - 1

    def dfs(path, seen):
        nonlocal best, n_exp
        n_exp += 1
        if len(path) > len(best):
            best = list(path)
        if n_exp >= max_expansions or len(path) + reach(path[-1], seen) <= len(best):
            return
        nb = sorted((w for w in G.neighbors(path[-1]) if w not in seen),
                    key=lambda w: (sum(1 for x in G.neighbors(w) if x not in seen), w))
        for w in nb:
            path.append(w)
            seen.add(w)
            dfs(path, seen)
            path.pop()
            seen.discard(w)

    for s in sorted(G.nodes, key=lambda v: (G.degree(v), v)):
        if n_exp >= max_expansions:
            break
        if 1 + reach(s, {s}) > len(best):
            dfs([s], {s})
    return best, n_exp, n_exp < max_expansions


def coupling_graph(backend) -> nx.Graph:
    G = nx.Graph()
    G.add_edges_from((int(a), int(b)) for a, b in backend.coupling_map.get_edges() if a != b)
    return G


# ----------------------------------------------------------------------------- automaton
def pixels(L: int, n_h: int = 4) -> tuple[list[int], list[int]]:
    xs = sorted({round(0.25 * (L - 1)), round(0.5 * (L - 1)), round(0.5 * (L - 1)) + 1})
    hs: list[int] = []
    for k in range(n_h):
        q = round((2 * k + 1) / (2 * n_h) * (L - 1))
        for d in (0, 1, -1, 2, -2, 3, -3):
            if 0 <= q + d < L and q + d not in xs and q + d not in hs:
                hs.append(q + d)
                break
    return xs, sorted(hs)


def qca_steps(L: int, T: int, rule: str, word) -> QuantumCircuit:
    """T Margolus steps on an open line of L cells (experiment 16's apply_pair, open-boundary partition)."""
    c = Circuit(L, name=f"qca-{rule}")
    for _ in range(T):
        for off in (0, 1):
            for a in range(off, L - 1, 2):
                apply_pair(c, rule, a, a + 1, word)
    return to_qiskit(c, with_measure=False)


def logical_circuit(L: int, T: int, rule: str, word, xs, hs, echo: bool) -> QuantumCircuit:
    qc = QuantumCircuit(L)
    for q in xs:
        qc.x(q)
    for q in hs:
        qc.h(q)
    body = qca_steps(L, T, rule, word)
    qc.compose(body, inplace=True)
    if echo:
        qc.barrier()
        qc.compose(body.inverse(), inplace=True)
        qc.barrier()
        for q in hs:
            qc.h(q)
    return qc


def to_stim_circuit(qc: QuantumCircuit) -> stim.Circuit:
    lines = []
    for inst in qc.data:
        name = inst.operation.name
        if name not in _STIM:
            raise ValueError(f"non-Clifford or unsupported gate {name!r}")
        if _STIM[name]:
            lines.append(_STIM[name] + " " + " ".join(str(qc.find_bit(q).index) for q in inst.qubits))
    return stim.Circuit("\n".join(lines))


def stim_exact(sc: stim.Circuit, L: int, R: int = LOCK_R) -> dict:
    """Exact ⟨Z_q⟩ ∈ {-1,0,1}, NN ⟨Z_i Z_i+1⟩ and every locked pair (both cells random, Z_i Z_j = ±1 in the stabilizer
    group) up to distance R. Z_i Z_j is a stabilizer iff the inverse tableau maps Z_i and Z_j to Paulis with equal
    X parts; its sign comes from peek_observable_expectation."""
    sim = stim.TableauSimulator()
    sim.set_num_qubits(L)
    sim.do(sc)
    z = np.array([sim.peek_z(q) for q in range(L)], dtype=np.int64)
    z2x = sim.current_inverse_tableau().to_numpy(bit_packed=True)[2][:L]
    det = z != 0
    zz = np.where(det[:-1] & det[1:], z[:-1] * z[1:], 0)
    locked = []
    for r in range(1, min(R, L - 1) + 1):
        cand = (~det[:-r]) & (~det[r:]) & (z2x[:-r] == z2x[r:]).all(axis=1)
        for i in map(int, np.flatnonzero(cand)):
            ps = stim.PauliString(L)
            ps[i] = "Z"
            ps[i + r] = "Z"
            s = int(round(sim.peek_observable_expectation(ps)))
            assert s in (-1, 1)
            locked.append([i, i + r, s])
            if r == 1:
                zz[i] = s
    return {"z": z.tolist(), "zz_nn": zz.tolist(), "locked": locked}


def row_string(p1: np.ndarray) -> str:
    """'0'/'1' for P(1) ≤ 0.1 / ≥ 0.9, '?' otherwise (a 'pixel row' of the automaton)."""
    return "".join("1" if p >= 0.9 else "0" if p <= 0.1 else "?" for p in p1)


# ----------------------------------------------------------------------------- build
def build(args) -> list[Item]:
    be = args.hw_backend
    G = coupling_graph(be)
    t0 = time.perf_counter()
    if args.path:                                  # pinned line (e.g. to re-analyse a job after the map changed)
        path, n_exp, exhausted = list(args.path), 0, False
        if not all(G.has_edge(path[i], path[i + 1]) for i in range(len(path) - 1)):
            raise SystemExit("--path is not a path of the backend coupling map")
    else:
        path, n_exp, exhausted = longest_path(G, args.path_expansions)
    t_path = time.perf_counter() - t0
    assert all(G.has_edge(path[i], path[i + 1]) for i in range(len(path) - 1)) and len(set(path)) == len(path)
    full = len(path)
    if args.max_path and args.max_path < len(path):
        s = (len(path) - args.max_path) // 2
        path = path[s:s + args.max_path]
    Lmax = len(path)
    lengths = sorted({min(L, Lmax) for L in (args.lengths or [Lmax, Lmax // 2])}, reverse=True)
    if args.hw_fake and args.submit:              # local Aer rehearsal guards (see HARDWARE.md)
        if max(lengths) > 20:
            raise SystemExit(f"local noisy Aer cannot simulate a {max(lengths)}-qubit line (it returns no shots); "
                             "rehearse with --max-path 10 — the device defaults stay the longest path")
        if len({args.shots > 2 ** L for L in lengths}) > 1:
            raise SystemExit(f"lengths {lengths} make Aer mix density-matrix (L ≤ log2 shots) and state-vector circuits in one "
                             "batch, which returns all-zero counts for the density-matrix ones; use --max-path 10")
    word = random_clifford_word(args.rule_seed) if args.rule == "rand_clifford" else None
    args.qca_info = {"backend_qubits": be.num_qubits, "coupling_edges": G.number_of_edges(),
                     "longest_path_found": full, "path_search_s": round(t_path, 3), "path_search_expansions": n_exp,
                     "path_search_exhausted": exhausted, "path_used": path, "L_values": lengths,
                     "rule": args.rule, "rule_word": word.describe() if word else None, "rule_seed": args.rule_seed}
    print(f"[{NAME}] longest simple path: {full} qubits ({n_exp} DFS expansions, {t_path:.2f} s, "
          f"{'exhaustive' if exhausted else 'budget-limited'}); using L = {lengths}; rule {args.rule}"
          + (f" {word.describe()}" if word else ""))
    items = []
    for L in lengths:
        s = (Lmax - L) // 2
        phys = path[s:s + L]
        xs, hs = pixels(L, args.h_pixels)
        for kind, Ts in (("fwd", args.steps), ("echo", args.echo_steps if L == Lmax else [])):
            for T in Ts:
                logical = logical_circuit(L, T, args.rule, word, xs, hs, echo=kind == "echo")
                t1 = time.perf_counter()
                sc = to_stim_circuit(logical)
                ex = stim_exact(sc, L)
                t_exact = (time.perf_counter() - t1) * 1e3
                t1 = time.perf_counter()
                ideal = sc.copy()
                ideal.append("M", range(L))
                floor = ideal.compile_sampler(seed=args.seed).sample(args.shots).astype(np.uint8)
                t_sample = (time.perf_counter() - t1) * 1e3
                if kind == "echo":         # U^-T U^T must give back the X pixels exactly
                    want = np.zeros(L, dtype=int)
                    want[xs] = 1
                    assert ex["z"] == (1 - 2 * want).tolist(), "echo circuit is not the identity on the seed"
                assert all((floor[:, q] == (1 - z) // 2).all() for q, z in enumerate(ex["z"]) if z), "Stim mismatch"
                qc = QuantumCircuit(QuantumRegister(be.num_qubits, "q"), ClassicalRegister(L, "c"),
                                    name=f"{kind}_L{L}_T{T}")
                qc.compose(logical, qubits=phys, inplace=True)
                qc.barrier(phys)                   # keep the last layer (diagonal gates before a measurement)
                for i, q in enumerate(phys):
                    qc.measure(q, i)
                ex.update({"det_fraction": float(np.mean(np.array(ex["z"]) != 0)),
                           "row": row_string((1 - np.array(ex["z"])) / 2), "stim_exact_ms": round(t_exact, 3),
                           "stim_sample_ms": round(t_sample, 3)})
                it = Item(label=f"{kind}_L{L}_T{T}", circuit=qc, exact=ex,
                          meta={"layout_group": "qca-path", "kind": kind, "L": L, "T": T, "steps_total": T * (2 if kind == "echo" else 1),
                                "cells_virtual": phys, "x_pixels": xs, "h_pixels": hs})
                it._floor = floor
                items.append(it)
    args.stim_scaling = stim_scaling(args.rule, word, max(args.steps), args.stim_sizes, args.h_pixels)
    return items


def stim_scaling(rule, word, T, sizes, n_h) -> list[dict]:
    """Stim-side cost of the exact reference for the same automaton at sizes far beyond any device."""
    out = []
    for L in sizes:
        t0 = time.perf_counter()
        xs, hs = pixels(L, n_h)
        step = to_stim_circuit(qca_steps(L, 1, rule, word))             # one step, then a REPEAT block
        prep = stim.Circuit(f"X {' '.join(map(str, xs))}" + (f"\nH {' '.join(map(str, hs))}" if hs else ""))
        sc = prep + step * T
        t1 = time.perf_counter()
        ex = stim_exact(sc, L, R=1)
        t2 = time.perf_counter()
        out.append({"L": L, "T": T, "cz": (L - 1) * T, "build_s": round(t1 - t0, 4), "exact_marginals_nn_ms": round((t2 - t1) * 1e3, 2),
                    "det_fraction": float(np.mean(np.array(ex["z"]) != 0))})
        print(f"[{NAME}] Stim exact reference L={L:6d} T={T}: {(t2 - t1) * 1e3:8.1f} ms "
              f"({(L - 1) * T} CZ; det fraction {out[-1]['det_fraction']:.3f})")
    return out


# ----------------------------------------------------------------------------- analyse
def _bits(counts: dict, L: int) -> tuple[np.ndarray, np.ndarray]:
    keys = list(counts)
    B = (np.frombuffer("".join(keys).encode(), dtype=np.uint8) - 48).reshape(len(keys), L).astype(np.float64)
    return B, np.array([counts[k] for k in keys], dtype=np.float64)


def _mi(p1, p2, p11):
    out = np.zeros_like(p11)
    for pj, pa, pb in ((p11, p1, p2), (p1 - p11, p1, 1 - p2), (p2 - p11, 1 - p1, p2), (1 - p1 - p2 + p11, 1 - p1, 1 - p2)):
        d = pa * pb
        ok = (pj > 1e-15) & (d > 1e-15)
        out = out + np.where(ok, pj * np.log2(np.where(ok, pj, 1) / np.where(ok, d, 1)), 0.0)
    return np.maximum(out, 0.0)


def circuit_metrics(B: np.ndarray, W: np.ndarray, ex: dict) -> dict[str, np.ndarray]:
    """Metrics for a batch of weight vectors W (n, U) over the distinct strings B (U, L). Returns arrays of length n."""
    S = W.sum(axis=1, keepdims=True)
    z_ex = np.array(ex["z"])
    p_ex = (1 - z_ex) / 2
    det = z_ex != 0
    zz_ex = np.array(ex["zz_nn"])
    P1 = W @ B / S                                          # (n, L)
    Z = 1 - 2 * B
    zz = W @ (Z[:, :-1] * Z[:, 1:]) / S                     # (n, L-1)
    p11 = W @ (B[:, :-1] * B[:, 1:]) / S
    mi = _mi(P1[:, :-1], P1[:, 1:], p11)
    lockb = (~det[:-1]) & (~det[1:]) & (zz_ex != 0)
    mi_ex = lockb.astype(float)
    err = np.abs(P1 - p_ex)
    pc = np.where(z_ex == -1, P1, 1 - P1)[:, det]          # P(correct) of deterministic cells
    m = {"marg_err": err.mean(1), "marg_err_det": err[:, det].mean(1) if det.any() else np.full(len(W), np.nan),
         "marg_err_rand": err[:, ~det].mean(1) if (~det).any() else np.full(len(W), np.nan),
         "det_ok90": (pc >= 0.9).mean(1) if det.any() else np.full(len(W), np.nan),
         "det_p_correct": pc.mean(1) if det.any() else np.full(len(W), np.nan),
         "zz_err": np.abs(zz - zz_ex).mean(1),
         "zz_err_locked": np.abs(zz - zz_ex)[:, lockb].mean(1) if lockb.any() else np.full(len(W), np.nan),
         "nn_mi_err": np.abs(mi - mi_ex).mean(1)}
    if ex["locked"]:
        lk = np.array(ex["locked"])
        m["locked_corr"] = (W @ (Z[:, lk[:, 0]] * Z[:, lk[:, 1]]) / S * lk[:, 2]).mean(1)
    else:
        m["locked_corr"] = np.full(len(W), np.nan)
    return m


def _decay_fit(xs, ys) -> tuple[float, float] | None:
    """log y = log A + x log f → (f, A); None if any y ≤ 0."""
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2 or (ys <= 0).any() or not np.isfinite(ys).all():
        return None
    b, a = np.polyfit(np.asarray(xs, dtype=float), np.log(ys), 1)
    return float(np.exp(b)), float(np.exp(a))


def path_calibration(backend, phys: list[int]) -> dict:
    try:
        props = backend.properties()
        ro = [props.readout_error(q) for q in phys]
        e2 = []
        for a, b in zip(phys[:-1], phys[1:]):
            for pair in ((a, b), (b, a)):
                try:
                    e2.append(props.gate_error("cz", list(pair)))
                    break
                except Exception:
                    continue
        return {"readout_error_median": float(np.median(ro)), "readout_error_mean": float(np.mean(ro)),
                "readout_error_max": float(np.max(ro)), "readout_only_p_correct": float(1 - np.mean(ro)),
                "cz_error_median": float(np.median(e2)) if e2 else None, "cz_error_mean": float(np.mean(e2)) if e2 else None,
                "cz_error_max": float(np.max(e2)) if e2 else None, "cz_bonds": len(e2)}
    except Exception as e:
        return {"unavailable": repr(e)[:120]}


def analyse(items, args) -> dict:
    rng = np.random.default_rng(args.seed)
    nb = args.n_boot
    rows, boot = [], {}
    G = coupling_graph(args.hw_backend)
    phys_paths = {}
    for it in items:
        L = it.meta["L"]
        if any(len(k) != L for k in it.counts):
            raise SystemExit(f"{it.label}: counts are not {L} bits wide — rebuild with the submission's --lengths/--path")
        B, w = _bits(it.counts, L)
        S = w.sum()
        Wb = rng.multinomial(int(S), w / S, size=nb).astype(np.float64)
        point = {k: float(v[0]) for k, v in circuit_metrics(B, w[None, :], it.exact).items()}
        bs = circuit_metrics(B, Wb, it.exact)
        se = {k: float(np.nanstd(v, ddof=1)) if np.isfinite(v).any() else None for k, v in bs.items()}
        fl = it._floor if getattr(it, "_floor", None) is not None else None
        floor = {}
        if fl is not None:
            fc = {}
            for r in fl:
                k = "".join("1" if b else "0" for b in r)
                fc[k] = fc.get(k, 0) + 1
            Bf, wf = _bits(fc, L)
            floor = {k: float(v[0]) for k, v in circuit_metrics(Bf, wf[None, :], it.exact).items()}
        phys = [int(it.physical_qubits[v]) for v in it.meta["cells_virtual"]] if it.physical_qubits else it.meta["cells_virtual"]
        is_path = all(G.has_edge(phys[i], phys[i + 1]) for i in range(L - 1))
        phys_paths[L] = phys
        p1 = w @ B / S
        row = {"label": it.label, "kind": it.meta["kind"], "L": L, "T": it.meta["T"], "steps_total": it.meta["steps_total"],
               "shots": int(S), "n_2q": it.n_2q, "depth_2q": it.depth_2q, "det_fraction": it.exact["det_fraction"],
               "n_locked_pairs": len(it.exact["locked"]), "physical_line_is_path": is_path,
               **point, "se": se, "floor": floor, "exact_row": it.exact["row"], "device_row": row_string(p1),
               "stim_exact_ms": it.exact["stim_exact_ms"], "stim_sample_ms": it.exact["stim_sample_ms"]}
        rows.append(row)
        boot[it.label] = bs
    # polarisation-decay fits (bootstrap replicas are independent per circuit)
    fits = {}
    for kind in ("fwd", "echo"):
        for L in sorted({r["L"] for r in rows if r["kind"] == kind}):
            sel = sorted((r for r in rows if r["kind"] == kind and r["L"] == L), key=lambda r: r["steps_total"])
            xs = [r["steps_total"] for r in sel]
            f0 = _decay_fit(xs, [2 * r["det_p_correct"] - 1 for r in sel])
            if f0 is None:
                continue
            reps = [_decay_fit(xs, [2 * boot[r["label"]]["det_p_correct"][b] - 1 for r in sel]) for b in range(nb)]
            fs = np.array([x[0] for x in reps if x is not None])
            fits[f"{kind}_L{L}"] = {"steps": xs, "polarisation": [2 * r["det_p_correct"] - 1 for r in sel],
                                    "f_per_step": f0[0], "loss_per_step": 1 - f0[0], "spam_A": f0[1],
                                    "se_f": float(fs.std(ddof=1)) if len(fs) > 2 else None}
    stim_ms = [r["stim_exact_ms"] for r in rows]
    Lmax = max(r["L"] for r in rows)
    out = {"config": {**args.qca_info, "steps": args.steps, "echo_steps": args.echo_steps, "h_pixels": args.h_pixels,
                      "n_boot": nb, "lock_r": LOCK_R},
           "physical_lines": {str(L): p for L, p in phys_paths.items()},
           "calibration_path": path_calibration(args.hw_backend, phys_paths[Lmax]),
           "per_circuit": rows, "decay_fits": fits,
           "stim_cost": {"exact_ms_per_circuit_max": max(stim_ms), "exact_ms_total": round(sum(stim_ms), 2),
                         "sample_ms_per_circuit_max": max(r["stim_sample_ms"] for r in rows), "scaling": args.stim_scaling}}
    # ---- printout
    f = lambda v, s=None, d=3: "  nan" if v is None or not np.isfinite(v) else (f"{v:.{d}f}" + (f"±{s:.{d}f}" if s else ""))
    print(f"\n[{NAME}] device vs Stim exact ({rows[0]['shots']} shots; ± = shot bootstrap SE; [floor] = ideal sampler)")
    print(f"  {'circuit':16s} {'CZ':>5s} {'det':>5s} {'|ΔP| all':>13s} {'|ΔP| det':>13s} {'|ΔP| rand':>13s} "
          f"{'det ok≥0.9':>13s} {'P(ok) det':>13s} {'|ΔZZ| NN':>13s} {'|ΔZZ| lock':>13s} {'lock corr':>13s} {'|ΔMI| NN':>13s}")
    for r in rows:
        se = r["se"]
        print(f"  {r['label']:16s} {r['n_2q']:5d} {r['det_fraction']:5.2f} "
              + " ".join(f"{f(r[k], se[k]):>13s}" for k in ("marg_err", "marg_err_det", "marg_err_rand", "det_ok90",
                                                          "det_p_correct", "zz_err", "zz_err_locked", "locked_corr", "nn_mi_err")))
        if r["floor"]:
            print(f"  {'   [floor]':16s} {'':5s} {'':5s} " + " ".join(f"{f(r['floor'][k]):>13s}" for k in (
                "marg_err", "marg_err_det", "marg_err_rand", "det_ok90", "det_p_correct", "zz_err", "zz_err_locked",
                "locked_corr", "nn_mi_err")))
    for r in rows:
        if not r["physical_line_is_path"]:
            print(f"  WARNING {r['label']}: the transpiled cells are not a path of the coupling map")
        if r["det_p_correct"] == r["det_p_correct"] and r["det_p_correct"] < 0.5:
            print(f"  WARNING {r['label']}: deterministic cells right with P = {r['det_p_correct']:.3f} < 0.5 — worse than "
                  "guessing; check the cell/bit mapping (or, on fake backends, the Aer batch issue in HARDWARE.md)")
    for k, v in fits.items():
        print(f"  decay {k:10s}: polarisation {['%.3f' % p for p in v['polarisation']]} at steps {v['steps']} → "
              f"loss per QCA step {v['loss_per_step']:.4f}" + (f" ± {v['se_f']:.4f}" if v['se_f'] else "") + f", SPAM A {v['spam_A']:.3f}")
    print(f"  calibration on the L={Lmax} line: {out['calibration_path']}")
    print(f"  Stim exact reference: ≤ {max(stim_ms):.1f} ms per circuit; scaling {[(s['L'], s['exact_marginals_nn_ms']) for s in args.stim_scaling]} (L, ms)")
    big = max(rows, key=lambda r: (r["kind"] == "fwd", r["L"], r["T"]))
    print(f"  pixel rows {big['label']} (0/1 = P ≤ 0.1 / ≥ 0.9, ? = in between):\n    exact  {big['exact_row']}\n    device {big['device_row']}")
    return out


def _extra(p):
    p.add_argument("--rule", default="rand_clifford", choices=RULES, help="experiment 16 two-cell rule")
    p.add_argument("--rule-seed", type=int, default=7, help="word of the rand_clifford rule (experiment 16 default 7)")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--echo-steps", type=int, nargs="+", default=[1, 2, 4, 8], help="echo control on the longest line")
    p.add_argument("--lengths", type=int, nargs="+", default=None, help="line lengths (default: longest path and half)")
    p.add_argument("--max-path", type=int, default=None, help="cap the line (local noisy rehearsal only)")
    p.add_argument("--path", type=int, nargs="+", default=None, help="pin the physical line instead of searching")
    p.add_argument("--h-pixels", type=int, default=4, help="cells seeded with H (0 = X-only seed)")
    p.add_argument("--path-expansions", type=int, default=50_000, help="DFS budget of the longest-path search")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--stim-sizes", type=int, nargs="+", default=[1024, 4096, 16384])


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=_extra, description=__doc__.split("\n")[0])
