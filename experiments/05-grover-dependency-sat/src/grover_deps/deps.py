"""Package dependency instance generator: PubGrub-style version resolution compiled to CNF.

Boolean var x_{p,v} = "install version v of package p". Clauses:
  (i)   exactly-one version per required package: at-least-one + pairwise at-most-one
  (ii)  dependency: x_{p,v} -> OR(allowed versions of q)   i.e.  (NOT x_{p,v}) OR x_{q,w1} OR ...
  (iii) conflict:   x_{p,v} -> NOT x_{q,w}                 i.e.  (NOT x_{p,v}) OR (NOT x_{q,w})

This is a simplified but faithful compilation of the core PubGrub/pip/npm version-selection
constraints down to propositional CNF (real resolvers add more clause types for "no version
satisfies range" and yanked/pre-release handling; out of scope for this quantum-search demo).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import random

from .cnf import CNF


@dataclass
class Package:
    name: str
    versions: list[str]           # e.g. ["1.0", "2.0"]
    # dependencies[v] = list of (dep_package_name, [allowed dep versions])
    dependencies: dict[str, list[tuple[str, list[str]]]]
    # conflicts[v] = list of (other_package_name, other_version)
    conflicts: dict[str, list[tuple[str, str]]]


class DependencyProblem:
    """Holds packages + the var<->(package,version) mapping and compiles to CNF."""

    def __init__(self, packages: list[Package]):
        self.packages = {p.name: p for p in packages}
        self.var_of: dict[tuple[str, str], int] = {}
        names = []
        idx = 0
        for p in packages:
            for v in p.versions:
                self.var_of[(p.name, v)] = idx
                names.append(f"{p.name}={v}")
                idx += 1
        self.n_vars = idx
        self.var_names = names

    def to_cnf(self) -> CNF:
        clauses: list[list[int]] = []
        descr: list[str] = []

        def lit(pkg: str, ver: str, positive: bool = True) -> int:
            v = self.var_of[(pkg, ver)] + 1
            return v if positive else -v

        for p in self.packages.values():
            # (i-a) at-least-one version installed
            clauses.append([lit(p.name, v) for v in p.versions])
            descr.append(f"install >=1 version of {p.name}")
            # (i-b) at-most-one (pairwise)
            for v1, v2 in combinations(p.versions, 2):
                clauses.append([lit(p.name, v1, False), lit(p.name, v2, False)])
                descr.append(f"not both {p.name}={v1} and {p.name}={v2}")
            # (ii) dependencies
            for v, deps in p.dependencies.items():
                for dep_pkg, allowed in deps:
                    if dep_pkg not in self.packages:
                        continue
                    allowed = [w for w in allowed if w in self.packages[dep_pkg].versions]
                    if not allowed:
                        # unsatisfiable dependency -> forbid installing p@v at all
                        clauses.append([lit(p.name, v, False)])
                        descr.append(f"{p.name}={v} has no satisfiable dependency on {dep_pkg} (forces {p.name}!={v})")
                        continue
                    clauses.append([lit(p.name, v, False)] + [lit(dep_pkg, w) for w in allowed])
                    descr.append(f"{p.name}={v} -> {dep_pkg} in {allowed}")
            # (iii) conflicts
            for v, confs in p.conflicts.items():
                for other_pkg, other_ver in confs:
                    if (other_pkg, other_ver) not in self.var_of:
                        continue
                    clauses.append([lit(p.name, v, False), lit(other_pkg, other_ver, False)])
                    descr.append(f"{p.name}={v} conflicts with {other_pkg}={other_ver}")

        return CNF(self.n_vars, clauses, list(self.var_names), descr)


def realistic_example() -> tuple[CNF, DependencyProblem, str]:
    """Hand-written example (documented in README): app depends on web 1.x or 2.x; web 2.x
    requires json>=2; plugin requires json<2. Installing app + plugin + web>=2 is UNSAT via the
    json conflict; the instance as given (app, web, json, plugin all required) has a single SAT
    solution: web=1.x, json=1.x (plugin's json<2 forces json=1.x, which forces web=1.x since
    web=2.x needs json>=2)."""
    app = Package("app", ["1.0"],
                   dependencies={"1.0": [("web", ["1.x", "2.x"])]}, conflicts={})
    web = Package("web", ["1.x", "2.x"],
                  dependencies={"2.x": [("json", ["2.x"])]}, conflicts={})
    json_pkg = Package("json", ["1.x", "2.x"], dependencies={}, conflicts={})
    plugin = Package("plugin", ["1.0"],
                      dependencies={"1.0": [("json", ["1.x"])]}, conflicts={})
    prob = DependencyProblem([app, web, json_pkg, plugin])
    cnf = prob.to_cnf()
    note = ("app=1.0 -> web in {1.x,2.x}; web=2.x -> json in {2.x}; plugin=1.0 -> json in {1.x}. "
            "Unique SAT solution: app=1.0, web=1.x, json=1.x, plugin=1.0 (web=2.x is excluded "
            "because it would force json=2.x, contradicting plugin's requirement of json=1.x).")
    return cnf, prob, note


def random_instance(seed: int, n_packages: int = 4, versions: tuple[int, int] = (2, 2),
                     max_deps: int = 2, max_conflicts: int = 1) -> tuple[CNF, DependencyProblem]:
    """Seeded random dependency graph: n_packages packages x versions[lo..hi] versions each,
    with a bounded number of dependency and conflict clauses so the compiled CNF stays small
    enough to fit the quantum-circuit qubit budget (see oracle.qubit_budget). Guarantees at
    least one satisfying assignment by construction (a random "designated install" is chosen
    first and all dependency/conflict clauses are generated so as not to contradict it)."""
    rng = random.Random(seed)
    names = [f"p{i}" for i in range(n_packages)]
    pkgs_versions = {n: [f"v{j}" for j in range(rng.randint(*versions))] for n in names}

    # pick a target satisfying assignment: exactly one version per package
    target = {n: rng.choice(vs) for n, vs in pkgs_versions.items()}

    dependencies: dict[str, dict[str, list[tuple[str, list[str]]]]] = {n: {} for n in names}
    conflicts: dict[str, dict[str, list[tuple[str, str]]]] = {n: {} for n in names}

    # dependency edges: p@v -> q in {allowed subset that always includes target[q] if v==target[p]}
    edges_added = 0
    order = names[:]
    rng.shuffle(order)
    for p in order:
        if edges_added >= max_deps:
            break
        others = [q for q in names if q != p]
        if not others:
            continue
        q = rng.choice(others)
        v = target[p]
        allowed = {target[q]}
        for w in pkgs_versions[q]:
            if rng.random() < 0.3:
                allowed.add(w)
        dependencies[p].setdefault(v, []).append((q, sorted(allowed)))
        edges_added += 1

    # conflict edges: p@v -> NOT q@w, only among versions NOT on the target path
    conf_added = 0
    for p in order:
        if conf_added >= max_conflicts:
            break
        others = [q for q in names if q != p]
        if not others:
            continue
        q = rng.choice(others)
        v_candidates = [v for v in pkgs_versions[p] if v != target[p]] or [target[p]]
        v = rng.choice(v_candidates)
        w_candidates = [w for w in pkgs_versions[q] if not (p == q and w == v)]
        if not w_candidates:
            continue
        w = rng.choice(w_candidates)
        if v == target[p] and w == target[q]:
            continue  # never conflict the designated solution with itself
        conflicts[p].setdefault(v, []).append((q, w))
        conf_added += 1

    packages = [Package(n, pkgs_versions[n], dependencies[n], conflicts[n]) for n in names]
    prob = DependencyProblem(packages)
    cnf = prob.to_cnf()
    # sanity: target must satisfy (guards against generator bugs)
    assignment = [0] * cnf.n_vars
    for n, v in target.items():
        assignment[prob.var_of[(n, v)]] = 1
    if not cnf.is_satisfied(assignment):
        # extremely rare pathological draw (e.g. duplicate conflict); regenerate deterministically
        return random_instance(seed + 100_003, n_packages, versions, max_deps, max_conflicts)
    return cnf, prob


def sized_instance(seed: int, n_vars: int, root_versions: int = 2, free_packages: int = 0,
                    allow_wide: bool = False) -> tuple[CNF, DependencyProblem]:
    """Budget-aware generator used for the Grover-circuit sweep: hits `n_vars` exactly and keeps
    the compiled CNF's clause count (hence ancilla count, see oracle.qubit_budget) low enough to
    fit the 24-qubit cap up to n_vars=10-11, while still exercising all three PubGrub-style
    clause types.

    Structure (all realistic package-resolution shapes, just biased small):
      - `root`      : `root_versions` versions, the only *pinned-branch* package -> each of its
                      versions forces a different `dep` version (clause type ii).
      - `dep`       : 2 versions, fully pinned by root's choice.
      - `confA`/`confB`: confA has 2 versions, confB has 1; a conflict clause (type iii) between
                      one confA version and confB's only version prunes confA to a single version
                      (confB is always installed, forced by its own at-least-one).
      - `free_i`    : 2-version packages with no dependents -- genuinely free version choices, as
                      in a real lockfile where several transitive deps accept any release. Each
                      doubles the number of satisfying assignments M (and so shrinks k_opt).
      - `pin_i`     : single-version packages (at-least-one becomes a unit clause) -- stand-ins
                      for already-resolved / single-release dependencies; 1 variable, 1 clause
                      each, used to hit `n_vars` exactly.

    Number of satisfying assignments: M = root_versions * 2**(free packages actually allocated).

    The `seed` varies the package order (hence variable indices and clause order), which root
    version pins which `dep` version, which `confA` version carries the conflict, and -- when
    `allow_wide` -- whether root has 2 or 3 versions.
    """
    if n_vars < root_versions + 2:
        raise ValueError(f"n_vars={n_vars} too small for root_versions={root_versions}")
    rng = random.Random(seed)
    if allow_wide and n_vars >= root_versions + 3:
        root_versions = rng.choice([root_versions, root_versions + 1])
    root = Package("root", [f"v{j}" for j in range(root_versions)], dependencies={}, conflicts={})
    used = root_versions
    packages = [root]

    if n_vars - used >= 2:
        dep_versions = [f"v{j}" for j in range(2)]
        dep = Package("dep", dep_versions, dependencies={}, conflicts={})
        # every root version forces a (seed-shuffled) specific `dep` version
        dep_targets = [rng.choice(dep_versions) for _ in root.versions]
        root.dependencies = {rv: [("dep", [dt])] for rv, dt in zip(root.versions, dep_targets)}
        packages.append(dep)
        used += 2

    n_free = 0
    while n_free < free_packages and n_vars - used >= 2:
        packages.append(Package(f"free{n_free}", ["v0", "v1"], dependencies={}, conflicts={}))
        used += 2
        n_free += 1

    if n_vars - used >= 3:
        confA = Package("confA", ["v0", "v1"], dependencies={}, conflicts={})
        confB = Package("confB", ["v0"], dependencies={}, conflicts={})
        confA.conflicts = {rng.choice(["v0", "v1"]): [("confB", "v0")]}
        packages += [confA, confB]
        used += 3

    n_plain = n_vars - used
    for i in range(n_plain):
        packages.append(Package(f"pin{i}", ["v0"], dependencies={}, conflicts={}))

    rng.shuffle(packages)
    prob = DependencyProblem(packages)
    cnf = prob.to_cnf()
    assert cnf.n_vars == n_vars, (cnf.n_vars, n_vars)
    sols = cnf.all_satisfying_assignments()
    expected_M = root_versions * 2 ** n_free
    if len(sols) != expected_M:
        raise RuntimeError(f"sized_instance seed={seed} n_vars={n_vars}: got {len(sols)} "
                           f"solutions, expected {expected_M}")
    return cnf, prob
