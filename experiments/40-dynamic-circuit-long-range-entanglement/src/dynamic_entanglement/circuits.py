"""GHZ preparation plans on a line of n qubits, and their qiskit / Stim circuits.

A *plan* is a list of layers of abstract operations on line positions 0 … n−1 (position i = i-th qubit of the
physical path). The same plan is turned into
  * a qiskit QuantumCircuit on explicit physical qubits (mid-circuit `measure`, `reset`, `if_test` feed-forward), and
  * a Stim circuit (exact stabilizer referee; optional circuit-level noise from calibration, see noise.py),
so the hardware circuit and its referee cannot drift apart.

Protocols (Bäumer et al., PRX Quantum 5, 030339 (2024), arXiv:2308.13065, adapted to a line on which every qubit ends
up in the GHZ state):
  unitary   H on the centre + CX ladder outwards (depth ⌈n/2⌉; `ladder="end"` gives the one-ended depth n−1 ladder)
  dynamic   Bell pairs on edges (2k, 2k+1) [depth 1] → fusion CX (2k−1)→2k → mid-circuit measurement of the K−1
            fusion qubits 2k (m_k = Z_{2k−1}Z_{2k} parity of neighbouring pairs) → reset (reuse="reset") → re-attach
            CX (2k+1)→2k → feed-forward X on block k conditioned on the XOR of the parities between block k and
            the centre block (`if_test` on a classical expression) → readout. Constant depth in n.
  deferred  the same circuit without the conditional gates; the X frame is applied to the readout in post-processing.

Frames. Without corrections the dynamic circuit leaves X^f |GHZ⟩, f_q = ⊕_{j ∈ F_q} m_j for a known index set F_q per
qubit (`Plan.frame_x`). Pauli frames commute with Pauli measurements, so
  Z readout: bit_q ⊕ f_q is the corrected bit;   X readout (X^⊗n): unaffected by an X frame (`Plan.frame_z` is empty
  for these protocols — kept general).
For a non-Pauli measurement basis (the parity-oscillation phases φ) the frame cannot be deferred: X M(φ) X = M(−φ),
so `deferred` has no parity-oscillation circuits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce

import numpy as np

PROTOCOLS = ("unitary", "dynamic", "deferred")
SHORT = {"unitary": "A", "dynamic": "B", "deferred": "C"}


@dataclass
class Op:
    name: str                       # "h" | "cx" | "m" (mid-circuit, into mid[idx]) | "r" | "xif" (X if ⊕ mid[cond])
    qubits: tuple[int, ...]
    idx: int | None = None          # mid-circuit record index for "m"
    cond: tuple[int, ...] = ()      # mid indices whose XOR conditions an "xif"


@dataclass
class Plan:
    n: int
    protocol: str
    reuse: str = "reset"
    ladder: str = "centre"
    layers: list[tuple[str, list[Op]]] = field(default_factory=list)   # kind ∈ {"1q", "2q", "meas", "reset", "ff"}
    n_mid: int = 0
    frame_x: list[tuple[int, ...]] = field(default_factory=list)       # per position: mid indices XOR-ed into its X frame
    frame_z: list[tuple[int, ...]] = field(default_factory=list)
    ref_block: int | None = None

    @property
    def n_cx(self) -> int:
        return sum(1 for _, L in self.layers for o in L if o.name == "cx")

    @property
    def depth_2q(self) -> int:
        return sum(1 for k, _ in self.layers if k == "2q")

    @property
    def n_ff(self) -> int:
        return sum(1 for _, L in self.layers for o in L if o.name == "xif")

    def summary(self) -> dict:
        return {"n": self.n, "protocol": self.protocol, "reuse": self.reuse if self.protocol != "unitary" else None,
                "ladder": self.ladder if self.protocol == "unitary" else None, "n_cx": self.n_cx,
                "depth_cx": self.depth_2q, "n_mid": self.n_mid, "n_if_test": self.n_ff,
                "max_cond_bits": max((len(o.cond) for _, L in self.layers for o in L if o.name == "xif"), default=0),
                "layers": [k for k, _ in self.layers]}


# ----------------------------------------------------------------------------- plans
def unitary_plan(n: int, ladder: str = "centre") -> Plan:
    p = Plan(n, "unitary", ladder=ladder)
    if ladder == "end":
        p.layers.append(("1q", [Op("h", (0,))]))
        for i in range(n - 1):
            p.layers.append(("2q", [Op("cx", (i, i + 1))]))
    elif ladder == "centre":
        c = (n - 2) // 2 if n > 1 else 0               # H on c, CX c→c+1, then both fronts move outwards
        p.layers.append(("1q", [Op("h", (c,))]))
        if n > 1:
            p.layers.append(("2q", [Op("cx", (c, c + 1))]))
        left, right = c, c + 1
        while left > 0 or right < n - 1:
            layer = []
            if left > 0:
                layer.append(Op("cx", (left, left - 1)))
                left -= 1
            if right < n - 1:
                layer.append(Op("cx", (right, right + 1)))
                right += 1
            p.layers.append(("2q", layer))
    else:
        raise ValueError(f"unknown ladder {ladder!r}")
    p.frame_x = [()] * n
    p.frame_z = [()] * n
    return p


def dynamic_plan(n: int, feedforward: bool = True, reuse: str = "reset") -> Plan:
    """Fusion of Bell pairs (see module docstring). reuse ∈ {"reset", "frame", "none"}: "frame" skips the reset and
    folds the fusion qubit's own outcome into its frame (it sits in |m⟩ after the measurement); "none" leaves the
    fusion qubits out of the state (they are then not part of the GHZ: only for ablations, not for the job)."""
    if n < 4:
        raise ValueError("dynamic GHZ needs n ≥ 4")
    if reuse not in ("reset", "frame", "none"):
        raise ValueError(reuse)
    K = n // 2                                          # pairs (2k, 2k+1), k = 0..K-1; fusion k joins blocks k-1, k
    p = Plan(n, "dynamic" if feedforward else "deferred", reuse=reuse)
    p.n_mid = K - 1
    r = (K - 1) // 2                                    # reference (centre) block: its frame is the identity
    p.ref_block = r

    def block_frame(k: int) -> tuple[int, ...]:        # mid indices j-1 for fusions j between block r and block k
        if k > r:
            return tuple(j - 1 for j in range(r + 1, k + 1))
        return tuple(j - 1 for j in range(k + 1, r + 1))

    p.layers.append(("1q", [Op("h", (2 * k,)) for k in range(K)]))
    p.layers.append(("2q", [Op("cx", (2 * k, 2 * k + 1)) for k in range(K)]))
    fus = [Op("cx", (2 * k - 1, 2 * k)) for k in range(1, K)]
    if n % 2:
        fus.append(Op("cx", (n - 2, n - 1)))           # odd n: the last qubit is attached to the last pair
    p.layers.append(("2q", fus))
    p.layers.append(("meas", [Op("m", (2 * k,), idx=k - 1) for k in range(1, K)]))
    frame = [()] * n
    for k in range(K):
        frame[2 * k + 1] = block_frame(k)
        frame[2 * k] = block_frame(k)
    if n % 2:
        frame[n - 1] = block_frame(K - 1)
    if reuse == "reset":
        p.layers.append(("reset", [Op("r", (2 * k,)) for k in range(1, K)]))
    if reuse in ("reset", "frame"):
        p.layers.append(("2q", [Op("cx", (2 * k + 1, 2 * k)) for k in range(1, K)]))
        if reuse == "frame":                            # |m_k⟩ ⊕ copy of block k  →  extra flip by m_k
            for k in range(1, K):
                frame[2 * k] = tuple(sorted(set(frame[2 * k]) ^ {k - 1}))
    p.frame_x = frame
    p.frame_z = [()] * n
    if feedforward:
        groups: dict[tuple[int, ...], list[int]] = {}
        for q in range(n):
            if reuse == "none" and q % 2 == 0 and 0 < q < 2 * K:
                continue
            if frame[q]:
                groups.setdefault(frame[q], []).append(q)
        p.layers.append(("ff", [Op("xif", tuple(qs), cond=c) for c, qs in sorted(groups.items(), key=lambda kv: kv[1])]))
        p.frame_x = [()] * n                            # corrected physically
    return p


def make_plan(n: int, protocol: str, reuse: str = "reset", ladder: str = "centre") -> Plan:
    if protocol == "unitary":
        return unitary_plan(n, ladder)
    if protocol in ("dynamic", "deferred"):
        return dynamic_plan(n, feedforward=protocol == "dynamic", reuse=reuse)
    raise ValueError(protocol)


def ghz_positions(plan: Plan) -> list[int]:
    """Positions that carry the GHZ state at the end (all of them unless reuse == 'none')."""
    if plan.protocol != "unitary" and plan.reuse == "none":
        K = plan.n // 2
        return [q for q in range(plan.n) if not (q % 2 == 0 and 0 < q < 2 * K)]
    return list(range(plan.n))


# ----------------------------------------------------------------------------- frames
def frame_bits(mid: np.ndarray, frames: list[tuple[int, ...]]) -> np.ndarray:
    """(shots, n_mid) mid-circuit bits → (shots, n) frame bits f_q = ⊕_{j ∈ frames[q]} mid[:, j]."""
    shots = mid.shape[0]
    out = np.zeros((shots, len(frames)), dtype=np.uint8)
    for q, F in enumerate(frames):
        if F:
            out[:, q] = np.bitwise_xor.reduce(mid[:, list(F)], axis=1)
    return out


# ----------------------------------------------------------------------------- qiskit
def basis_angles(basis: str | float) -> float | None:
    """'Z' → None (no rotation), 'X' → 0.0, a float φ → φ (measure cos φ X + sin φ Y on every qubit)."""
    if basis == "Z":
        return None
    if basis == "X":
        return 0.0
    return float(basis)


def to_qiskit(plan: Plan, phys: list[int], num_qubits: int, basis: str | float = "Z", name: str | None = None):
    """Circuit on explicit physical qubits phys[i] (position i), registers `mid` (if any mid-circuit measurement)
    then `fin` (n bits, bit i = position i). basis: 'Z', 'X' or a phase φ (Rz(−φ) then H)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    if len(phys) != plan.n:
        raise ValueError("phys must list one physical qubit per position")
    regs = [QuantumRegister(num_qubits, "q")]
    mid = ClassicalRegister(plan.n_mid, "mid") if plan.n_mid else None
    if mid is not None:
        regs.append(mid)
    fin = ClassicalRegister(plan.n, "fin")
    regs.append(fin)
    qc = QuantumCircuit(*regs, name=name or f"{plan.protocol}_n{plan.n}")
    P = lambda i: phys[i]
    for kind, ops in plan.layers:
        for o in ops:
            if o.name == "h":
                qc.h(P(o.qubits[0]))
            elif o.name == "cx":
                qc.cx(P(o.qubits[0]), P(o.qubits[1]))
            elif o.name == "m":
                qc.measure(P(o.qubits[0]), mid[o.idx])
            elif o.name == "r":
                qc.reset(P(o.qubits[0]))
            elif o.name == "xif":
                bits = [mid[j] for j in o.cond]
                cond = expr.lift(bits[0]) if len(bits) == 1 else reduce(expr.bit_xor, bits)
                with qc.if_test(cond):
                    for q in o.qubits:
                        qc.x(P(q))
            else:
                raise ValueError(o.name)
    phi = basis_angles(basis)
    qs = [P(i) for i in range(plan.n)]
    if phi is not None:
        if phi != 0.0:
            for q in qs:
                qc.rz(-phi, q)
        for q in qs:
            qc.h(q)
    qc.barrier(qs)
    for i, q in enumerate(qs):
        qc.measure(q, fin[i])
    return qc


# ----------------------------------------------------------------------------- stim
def to_stim(plan: Plan, basis: str = "Z", noise=None, feedback: bool | None = None, final: str = "measure"):
    """Stim circuit of the plan on positions 0 … n−1, measurement records = mid (in index order) then fin (position
    order) — the same column order as the harness's joint counts. `noise` is a noise.NoiseModel or None (exact).
    Feed-forward ("xif") becomes classically controlled X (`CX rec[-k] q`), one per condition bit.
    Only Pauli bases ('Z', 'X') — Stim is a Clifford simulator. final="mpp" replaces the readout by a noiseless
    measurement of the GHZ generators (Z_a Z_b for neighbouring GHZ positions, then X^⊗g): the true state fidelity."""
    import stim

    if basis not in ("Z", "X"):
        raise ValueError("Stim referee: basis must be 'Z' or 'X'")
    c = stim.Circuit()
    nm = noise
    active = np.zeros(plan.n, dtype=bool)               # qubits that have left |0⟩ (idle noise only applies to these)
    acc = np.zeros(plan.n)                              # accumulated idle time, flushed before the next op on a qubit
    n_rec = 0
    mid_rec: dict[int, int] = {}

    def flush(qs):                                      # T1/T2 Pauli channels form a semigroup: one channel per gap
        if nm:
            for q in qs:
                if acc[q] > 0:
                    nm.idle_channel(c, q, acc[q])
                    acc[q] = 0.0

    for kind, ops in plan.layers:
        touched: set[int] = set()
        if kind == "ff" and feedback is False:
            ops = []
        for o in ops:
            flush(o.qubits)
            if o.name == "h":
                q = o.qubits[0]
                c.append("H", [q])
                if nm:
                    nm.after_1q(c, [q])
                active[q] = True
                touched.add(q)
            elif o.name == "cx":
                a, b = o.qubits
                c.append("CX", [a, b])
                if nm:
                    nm.after_cx(c, a, b)
                active[[a, b]] = True
                touched.update((a, b))
            elif o.name == "m":
                q = o.qubits[0]
                if nm:
                    nm.measure(c, [q])
                else:
                    c.append("M", [q])
                mid_rec[o.idx] = n_rec
                n_rec += 1
                active[q] = False                        # collapsed: no coherence left to lose
                touched.add(q)
            elif o.name == "r":
                q = o.qubits[0]
                c.append("R", [q])
                if nm:
                    nm.after_reset(c, [q])
                touched.add(q)
            elif o.name == "xif":
                for q in o.qubits:
                    for j in o.cond:
                        c.append("CX", [stim.target_rec(mid_rec[j] - n_rec), q])
                    if nm:
                        nm.after_conditional_x(c, [q])
            else:
                raise ValueError(o.name)
        if nm and nm.idle_noise:
            t = nm.layer_time(kind)
            for q in range(plan.n):
                if active[q] and q not in touched:
                    acc[q] += t
    qs = list(range(plan.n))
    flush(qs)
    if final == "mpp":
        pos = ghz_positions(plan)
        for a, b in zip(pos[:-1], pos[1:]):
            c.append("MPP", [stim.target_z(a), stim.target_combiner(), stim.target_z(b)])
        xs = []
        for i, q in enumerate(pos):
            if i:
                xs.append(stim.target_combiner())
            xs.append(stim.target_x(q))
        c.append("MPP", xs)
        return c
    if basis == "X":
        c.append("H", qs)
        if nm:
            nm.after_1q(c, qs)
    if nm:
        nm.measure(c, qs)
    else:
        c.append("M", qs)
    return c


def without_frame(plan: Plan) -> Plan:
    """The same plan with its Pauli frame discarded: the 'ignore the mid-circuit outcomes' control."""
    import dataclasses
    return dataclasses.replace(plan, frame_x=[()] * plan.n, frame_z=[()] * plan.n)


def stim_records(circuit, shots: int, seed: int, n_mid: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample (mid, fin) bit arrays (uint8) from a Stim circuit built by to_stim."""
    s = circuit.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    return s[:, :n_mid], s[:, n_mid:]


def stim_check_stabilizers(plan: Plan) -> dict:
    """Exact check with a Stim TableauSimulator: run the plan once (random mid outcomes), apply the classical frame,
    and verify every GHZ generator (Z_i Z_i+1 for neighbouring GHZ positions, X^⊗GHZ) has expectation +1.
    For `dynamic` the feed-forward is applied by Stim itself; for `deferred` the frame is applied here as Pauli X
    gates — the equivalence of the two is what the post-processing relies on."""
    import stim

    sim = stim.TableauSimulator()
    sim.set_num_qubits(plan.n)
    mids: dict[int, bool] = {}
    for kind, ops in plan.layers:
        for o in ops:
            if o.name == "h":
                sim.h(o.qubits[0])
            elif o.name == "cx":
                sim.cx(*o.qubits)
            elif o.name == "m":
                mids[o.idx] = sim.measure(o.qubits[0])
            elif o.name == "r":
                sim.reset(o.qubits[0])
            elif o.name == "xif":
                if reduce(lambda a, b: a ^ b, (mids[j] for j in o.cond), False):
                    for q in o.qubits:
                        sim.x(q)
    mid = np.array([[mids[j] for j in range(plan.n_mid)]], dtype=np.uint8) if plan.n_mid else np.zeros((1, 0), np.uint8)
    f = frame_bits(mid, plan.frame_x)[0]
    for q in range(plan.n):
        if f[q]:
            sim.x(q)
    pos = ghz_positions(plan)
    vals = []
    for a, b in zip(pos[:-1], pos[1:]):
        ps = stim.PauliString(plan.n)
        ps[a] = "Z"
        ps[b] = "Z"
        vals.append(sim.peek_observable_expectation(ps))
    ps = stim.PauliString(plan.n)
    for q in pos:
        ps[q] = "X"
    vx = sim.peek_observable_expectation(ps)
    return {"zz": vals, "x_all": vx, "ok": all(v == 1 for v in vals) and vx == 1, "mid": mid[0].tolist()}
