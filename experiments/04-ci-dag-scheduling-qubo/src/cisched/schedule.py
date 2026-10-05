"""Schedules, validity, and the classical schedulers: FIFO-by-label (what a CI server does), HEFT
(Topcuoglu et al. 2002) with an optional cost term, and a simulated-annealing local search over
(priority keys, machine assignment) decoded by insertion list scheduling."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from .instances import Instance


@dataclass
class Schedule:
    start: np.ndarray       # J
    machine: np.ndarray     # J ints

    def finish(self, inst: Instance) -> np.ndarray:
        return np.array([self.start[j] + inst.mdur(j, int(self.machine[j])) for j in range(inst.J)])


def evaluate(inst: Instance, s: Schedule, lam: float = 0.0) -> dict:
    """Validity (compatibility, precedence, machine non-overlap), makespan, cost, scalarised objective."""
    J = inst.J; viol = 0
    fin = np.zeros(J)
    for j in range(J):
        m = int(s.machine[j]); d = inst.mdur(j, m)
        if not np.isfinite(d):
            viol += 1; d = 0.0
        fin[j] = s.start[j] + d
    for a, b in inst.edges:
        if s.start[b] < fin[a] - 1e-9:
            viol += 1
    for m in range(inst.M):
        js = [j for j in range(J) if int(s.machine[j]) == m]
        js.sort(key=lambda j: s.start[j])
        for i in range(1, len(js)):
            if s.start[js[i]] < fin[js[i - 1]] - 1e-9:
                viol += 1
    cost = float(sum(inst.mdur(j, int(s.machine[j])) * inst.cost[inst.machines[int(s.machine[j])]]
                     for j in range(J) if np.isfinite(inst.mdur(j, int(s.machine[j])))))
    mk = float(fin.max()) if J else 0.0
    return {"valid": viol == 0, "violations": viol, "makespan": mk, "cost": cost, "objective": mk + lam * cost}


def objective(inst: Instance, s: Schedule, lam: float = 0.0) -> float:
    e = evaluate(inst, s, lam)
    return e["objective"] if e["valid"] else float("inf")


def critical_path_lb(inst: Instance) -> float:
    """Longest path with minimum durations (a valid lower bound on the makespan)."""
    lp = {}
    for j in inst.topo():
        lp[j] = inst.min_dur(j) + max((lp[p] for p in inst.preds(j)), default=0.0)
    return float(max(lp.values())) if lp else 0.0


# ---------------------------------------------------------------- insertion list scheduling
def _earliest_slot(busy: list[tuple[float, float]], ready: float, d: float, insertion: bool) -> float:
    """Earliest start >= ready of a job of length d on a machine with sorted busy intervals."""
    if not busy:
        return ready
    if insertion:
        t = ready
        for (a, b) in busy:
            if t + d <= a + 1e-9:
                return t
            t = max(t, b)
        return t
    return max(ready, busy[-1][1])


def list_schedule(inst: Instance, priority: np.ndarray, machine_of=None, lam: float = 0.0, insertion: bool = True) -> Schedule:
    """Pick, among ready jobs, the one with the highest priority; place it on `machine_of[j]` if given,
    else on the compatible machine minimising EFT + lam * cost (insertion-based, HEFT policy)."""
    J = inst.J
    start = np.zeros(J); mach = np.zeros(J, dtype=int)
    busy: list[list[tuple[float, float]]] = [[] for _ in range(inst.M)]
    fin = np.zeros(J); done = np.zeros(J, dtype=bool)
    npred = np.array([len(inst.preds(j)) for j in range(J)])
    preds = [inst.preds(j) for j in range(J)]
    for _ in range(J):
        ready_jobs = [j for j in range(J) if not done[j] and all(done[p] for p in preds[j])]
        j = max(ready_jobs, key=lambda q: (priority[q], -q))
        ready = max((fin[p] for p in preds[j]), default=0.0)
        cands = [int(machine_of[j])] if machine_of is not None and machine_of[j] is not None else inst.compatible(j)
        best = None
        for m in cands:
            d = inst.mdur(j, m)
            if not np.isfinite(d):
                continue
            t = _earliest_slot(busy[m], ready, d, insertion)
            score = t + d + lam * d * inst.cost[inst.machines[m]]
            if best is None or score < best[0] - 1e-12:
                best = (score, m, t, d)
        _, m, t, d = best
        start[j] = t; mach[j] = m; fin[j] = t + d; done[j] = True
        busy[m].append((t, t + d)); busy[m].sort()
    return Schedule(start, mach)


# ---------------------------------------------------------------- baselines
def default_label(inst: Instance, j: int) -> int:
    """Developer default: the cheapest compatible runner type (per-minute price)."""
    types = sorted({inst.machines[m] for m in inst.compatible(j)}, key=lambda r: (inst.cost[r], r))
    return types[0]


def fifo_default(inst: Instance) -> tuple[Schedule, dict]:
    """What a CI server does: each job carries a fixed `runs-on` label (cheapest compatible type);
    jobs enter a FIFO queue when their `needs:` finish; a runner that frees up takes the first queued job
    with its label (online, non-delay, no insertion, no runner choice)."""
    t0 = time.perf_counter()
    J = inst.J
    label = [default_label(inst, j) for j in range(J)]
    start = np.full(J, np.nan); mach = np.zeros(J, dtype=int); fin = np.full(J, np.inf)
    free_at = np.zeros(inst.M); queued: list[tuple[float, int]] = []; enqueued = set(); done = set()
    t = 0.0
    while len(done) < J:
        for j in range(J):
            if j not in enqueued and all(p in done for p in inst.preds(j)):
                ready = max((fin[p] for p in inst.preds(j)), default=0.0)
                queued.append((ready, j)); enqueued.add(j)
        queued.sort()
        progressed = False
        for m in sorted(range(inst.M), key=lambda m: free_at[m]):
            if free_at[m] > t + 1e-9:
                continue
            for i, (ready, j) in enumerate(queued):
                if ready <= t + 1e-9 and inst.machines[m] == label[j]:
                    d = inst.mdur(j, m); start[j] = t; mach[j] = m; fin[j] = t + d; free_at[m] = t + d
                    queued.pop(i); progressed = True; break
        for j in range(J):
            if j in enqueued and j not in done and fin[j] <= t + 1e-9 and not np.isnan(start[j]):
                done.add(j)
        if not progressed:
            nxt = [fin[j] for j in range(J) if not np.isnan(start[j]) and fin[j] > t + 1e-9]
            nxt += [r for r, _ in queued if r > t + 1e-9]
            if not nxt:
                break
            t = min(nxt)
        # completions at time t are registered at the top of the next iteration
        for j in range(J):
            if not np.isnan(start[j]) and fin[j] <= t + 1e-9:
                done.add(j)
    return Schedule(start, mach), {"time_s": time.perf_counter() - t0}


def upward_rank(inst: Instance) -> np.ndarray:
    wbar = np.array([np.mean([inst.mdur(j, m) for m in inst.compatible(j)]) for j in range(inst.J)])
    rank = np.zeros(inst.J)
    for j in reversed(inst.topo()):
        rank[j] = wbar[j] + max((rank[s] for s in inst.succs(j)), default=0.0)
    return rank


def heft(inst: Instance, lam: float = 0.0) -> tuple[Schedule, dict]:
    """HEFT: upward-rank priority, insertion-based earliest-finish-time machine choice (+ lam * cost)."""
    t0 = time.perf_counter()
    s = list_schedule(inst, upward_rank(inst), lam=lam, insertion=True)
    return s, {"time_s": time.perf_counter() - t0}


def local_search(inst: Instance, lam: float = 0.0, iters: int = 2000, restarts: int = 4, seed: int = 0,
                 T0: float = 2.0, T1: float = 0.02) -> tuple[Schedule, dict]:
    """Simulated annealing on (priority keys, machine assignment) decoded by insertion list scheduling;
    starts from HEFT's priorities and machines. The classical metaheuristic control on the real objective."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    compat = [inst.compatible(j) for j in range(inst.J)]
    h, _ = heft(inst, lam)
    best_s, best_f = h, objective(inst, h, lam)
    for r in range(restarts):
        keys = upward_rank(inst) + rng.normal(0, 1e-3, inst.J) if r == 0 else rng.random(inst.J) * inst.J
        mach = np.array(h.machine) if r == 0 else np.array([rng.choice(c) for c in compat])
        s = list_schedule(inst, keys, mach, lam); f = objective(inst, s, lam)
        for it in range(iters):
            T = T0 * (T1 / T0) ** (it / max(iters - 1, 1))
            k2, m2 = keys.copy(), mach.copy()
            j = int(rng.integers(inst.J))
            if rng.random() < 0.5 or len(compat[j]) == 1:
                k2[j] = rng.random() * inst.J
            else:
                m2[j] = rng.choice([m for m in compat[j] if m != mach[j]])
            s2 = list_schedule(inst, k2, m2, lam); f2 = objective(inst, s2, lam)
            if f2 <= f or rng.random() < np.exp(-(f2 - f) / T):
                keys, mach, s, f = k2, m2, s2, f2
                if f < best_f - 1e-12:
                    best_s, best_f = s, f
    return best_s, {"time_s": time.perf_counter() - t0, "restarts": restarts, "iters": iters}
