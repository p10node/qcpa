"""CI/CD pipeline instances: job DAGs with per-runner-type durations and costs.

Two families:
* `pipelines()`  - hand-written workflow archetypes (shapes taken from GitHub Actions `needs:` graphs as
  surveyed by Decan, Mens, Mazrae & Golzadeh, SANER 2022, and the GitHub docs); job classes carry a base
  duration and a per-runner speed factor (None = incompatible, e.g. no Docker on macOS runners,
  GPU jobs only on GPU runners). Durations are integer minutes (GitHub bills per started minute).
* `topcuoglu(v, alpha, beta, ...)` - the random-DAG generator of Topcuoglu, Hariri & Wu, IEEE TPDS 13(3) 2002
  (the HEFT paper), with CCR = 0: CI artifacts always go through the artifact store, so there is no
  machine-locality communication term.

Runner types and prices are GitHub-hosted runner list prices (USD / minute, 2025): Linux 2-core 0.008,
Linux 8-core 0.032, macOS 0.08, Linux GPU (T4) 0.07.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import networkx as nx

RUNNER_TYPES = ["linux-2c", "linux-8c", "macos", "gpu"]
RUNNER_COST = np.array([0.008, 0.032, 0.08, 0.07])       # USD per minute

# job class -> (base minutes, speed factor per runner type; None = incompatible)
JOB_CLASSES = {
    "lint":        (2,  [1.0, 0.7, 0.8, 1.0]),
    "build":       (8,  [1.0, 0.45, 0.8, 1.0]),
    "unit":        (6,  [1.0, 0.4, 0.8, 1.0]),
    "integ":       (12, [1.0, 0.6, 0.9, 1.0]),
    "e2e":         (15, [1.0, 0.8, 1.0, 1.0]),
    "docker":      (6,  [1.0, 0.5, None, 1.0]),
    "docs":        (3,  [1.0, 0.7, 0.8, 1.0]),
    "macos_build": (10, [None, None, 1.0, None]),
    "macos_test":  (8,  [None, None, 1.0, None]),
    "gpu_train":   (20, [None, None, None, 1.0]),
    "gpu_eval":    (6,  [None, None, None, 1.0]),
    "deploy":      (3,  [1.0, 1.0, None, 1.0]),
    "publish":     (2,  [1.0, 1.0, 1.0, 1.0]),
}

POOLS = {"small": [0, 1], "mid": [0, 0, 1], "big": [0, 0, 0, 1, 1], "std": [0, 0, 1, 2, 3]}


@dataclass
class Instance:
    name: str
    kind: str
    jobs: list[str]
    dur: np.ndarray                 # J x R integer minutes, np.inf if incompatible
    machines: list[int]             # machine index -> runner type index
    edges: list[tuple[int, int]]    # (pred, succ)
    cost: np.ndarray = field(default_factory=lambda: RUNNER_COST.copy())
    runner_types: list[str] = field(default_factory=lambda: list(RUNNER_TYPES))

    @property
    def J(self) -> int:
        return len(self.jobs)

    @property
    def M(self) -> int:
        return len(self.machines)

    @property
    def R(self) -> int:
        return self.dur.shape[1]

    def mdur(self, j: int, m: int) -> float:
        return float(self.dur[j, self.machines[m]])

    def compatible(self, j: int) -> list[int]:
        return [m for m in range(self.M) if np.isfinite(self.mdur(j, m))]

    def graph(self) -> nx.DiGraph:
        G = nx.DiGraph(); G.add_nodes_from(range(self.J)); G.add_edges_from(self.edges)
        return G

    def preds(self, j: int) -> list[int]:
        return [a for a, b in self.edges if b == j]

    def succs(self, j: int) -> list[int]:
        return [b for a, b in self.edges if a == j]

    def sinks(self) -> list[int]:
        s = {a for a, _ in self.edges}
        return [j for j in range(self.J) if j not in s]

    def topo(self) -> list[int]:
        return list(nx.topological_sort(self.graph()))

    def min_dur(self, j: int) -> float:
        return float(min(self.mdur(j, m) for m in self.compatible(j)))

    def rescale(self, slot: int) -> "Instance":
        """Durations in slots of `slot` minutes (rounded up) and per-slot costs."""
        d = np.where(np.isfinite(self.dur), np.ceil(self.dur / slot), np.inf)
        return Instance(self.name, self.kind, self.jobs, d, list(self.machines), list(self.edges),
                        self.cost * slot, self.runner_types)

    def stats(self) -> dict:
        G = self.graph()
        lp = nx.dag_longest_path_length(G, default_weight=1) + 1 if self.edges else 1
        level = {}
        for j in self.topo():
            level[j] = 1 + max((level[p] for p in self.preds(j)), default=0)
        width = max(sum(1 for j in level if level[j] == l) for l in set(level.values()))
        return {"J": self.J, "M": self.M, "n_edges": len(self.edges), "depth": lp, "width": width, "width_per_machine": width / self.M,
                "sinks": len(self.sinks()), "mean_out_degree": len(self.edges) / self.J,
                "compat_frac": float(np.isfinite(self.dur).mean())}


def _durations(classes: list[str], rng: np.random.Generator, jitter: float = 0.25) -> np.ndarray:
    J, R = len(classes), len(RUNNER_TYPES)
    d = np.full((J, R), np.inf)
    for j, c in enumerate(classes):
        base, f = JOB_CLASSES[c]
        base = base * float(np.exp(rng.normal(0.0, jitter)))
        for r in range(R):
            if f[r] is not None:
                d[j, r] = max(1.0, np.ceil(base * f[r]))
    return d


def _pipeline(name, spec, edges, pool, rng) -> Instance:
    jobs = [s[0] for s in spec]; classes = [s[1] for s in spec]
    idx = {n: i for i, n in enumerate(jobs)}
    E = [(idx[a], idx[b]) for a, b in edges]
    return Instance(name, "pipeline", jobs, _durations(classes, rng), list(POOLS[pool]), E)


def pipelines(rng: np.random.Generator) -> list[Instance]:
    """Eight workflow archetypes. Small ones (J <= 5) exist for the <= 20-qubit QAOA regime."""
    out = []
    # tiny chain / diamond / fan-out (QAOA regime)
    out.append(_pipeline("chain3", [("build", "build"), ("test", "unit"), ("deploy", "deploy")],
                         [("build", "test"), ("test", "deploy")], "small", rng))
    out.append(_pipeline("diamond4", [("lint", "lint"), ("build", "build"), ("docs", "docs"), ("test", "unit")],
                         [("lint", "build"), ("lint", "docs"), ("build", "test"), ("docs", "test")], "small", rng))
    out.append(_pipeline("fanout5", [("build", "build"), ("t1", "unit"), ("t2", "unit"), ("t3", "integ"), ("deploy", "deploy")],
                         [("build", "t1"), ("build", "t2"), ("build", "t3"), ("t1", "deploy"), ("t2", "deploy"), ("t3", "deploy")], "mid", rng))
    # library with a test matrix
    out.append(_pipeline("lib-matrix", [("lint", "lint"), ("build", "build"), ("py311", "unit"), ("py312", "unit"), ("py313", "unit"), ("publish", "publish")],
                         [("lint", "build"), ("build", "py311"), ("build", "py312"), ("build", "py313"),
                          ("py311", "publish"), ("py312", "publish"), ("py313", "publish")], "mid", rng))
    # web app with staging
    out.append(_pipeline("web-app", [("lint", "lint"), ("build", "build"), ("unit", "unit"), ("integ", "integ"), ("e2e", "e2e"), ("docker", "docker"),
                                     ("deploy-stg", "deploy"), ("e2e-stg", "e2e"), ("deploy-prod", "deploy")],
                         [("lint", "build"), ("build", "unit"), ("build", "integ"), ("build", "e2e"), ("unit", "docker"), ("integ", "docker"),
                          ("e2e", "docker"), ("docker", "deploy-stg"), ("deploy-stg", "e2e-stg"), ("e2e-stg", "deploy-prod")], "std", rng))
    # cross-platform
    out.append(_pipeline("cross-platform", [("lint", "lint"), ("build-linux", "build"), ("build-macos", "macos_build"), ("test-linux", "unit"),
                                            ("test-macos", "macos_test"), ("package", "docker"), ("release", "publish")],
                         [("lint", "build-linux"), ("lint", "build-macos"), ("build-linux", "test-linux"), ("build-macos", "test-macos"),
                          ("test-linux", "package"), ("test-macos", "release"), ("package", "release")], "std", rng))
    # ML pipeline with GPU stages
    out.append(_pipeline("ml-pipeline", [("lint", "lint"), ("unit", "unit"), ("validate", "docs"), ("train", "gpu_train"), ("eval", "gpu_eval"),
                                         ("docs", "docs"), ("docker", "docker"), ("deploy", "deploy")],
                         [("lint", "unit"), ("lint", "validate"), ("unit", "train"), ("validate", "train"), ("train", "eval"),
                          ("eval", "docs"), ("eval", "docker"), ("docs", "deploy"), ("docker", "deploy")], "std", rng))
    # monorepo, three services
    spec, edges = [], []
    for s in ("a", "b", "c"):
        spec += [(f"build-{s}", "build"), (f"test-{s}", "unit")]
        edges += [(f"build-{s}", f"test-{s}"), (f"test-{s}", "integ")]
    spec += [("integ", "integ")] + [(f"docker-{s}", "docker") for s in "abc"] + [("deploy", "deploy")]
    edges += [("integ", f"docker-{s}") for s in "abc"] + [(f"docker-{s}", "deploy") for s in "abc"]
    out.append(_pipeline("monorepo", spec, edges, "std", rng))
    return out


def topcuoglu(v: int, rng: np.random.Generator, alpha: float = 1.0, out_degree: int = 2, beta: float = 0.5,
              mean_w: float = 8.0, pool: str = "mid", name: str | None = None) -> Instance:
    """Random layered DAG (Topcuoglu et al. 2002 §5.1): height ~ sqrt(v)/alpha, width ~ alpha*sqrt(v),
    w_i ~ U(0, 2 mean_w), w_{i,r} ~ U(w_i (1 - beta/2), w_i (1 + beta/2)); linux-only runner types."""
    height = max(2, int(round(np.sqrt(v) / alpha)))
    levels: list[list[int]] = [[l] for l in range(height)]          # one job per level, rest random
    for j in range(height, v):
        levels[int(rng.integers(0, height))].append(j)
    edges = []
    for l in range(height - 1):
        for j in levels[l]:
            targets = [t for l2 in range(l + 1, height) for t in levels[l2]]
            k = min(out_degree, len(targets))
            for t in rng.choice(targets, size=k, replace=False):
                edges.append((int(j), int(t)))
        # every node in level l+1 needs a predecessor
        for t in levels[l + 1]:
            if not any(b == t for _, b in edges):
                edges.append((int(rng.choice(levels[l])), int(t)))
    edges = sorted(set(edges))
    R = len(RUNNER_TYPES)
    d = np.full((v, R), np.inf)
    for j in range(v):
        w = rng.uniform(0.0, 2 * mean_w)
        for r in (0, 1):                                  # linux-only, unrelated machines
            d[j, r] = max(1.0, np.ceil(rng.uniform(w * (1 - beta / 2), w * (1 + beta / 2))))
    jobs = [f"j{j}" for j in range(v)]
    return Instance(name or f"topcuoglu-v{v}", "random", jobs, d, list(POOLS[pool]), edges)
