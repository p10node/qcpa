"""Feature-model DSL, CNF translation, DIMACS reader, textbook models and a random
feature-model generator.

Feature models (Kang et al. 1990, FODA; see Benavides, Segura & Ruiz-Cortes 2010 for a
survey with CNF encodings) are trees of features connected by

  * mandatory   parent -> child AND child -> parent   (child selected iff parent is)
  * optional    child -> parent                        (child may be dropped)
  * alternative (xor group)   exactly one child selected iff parent selected
  * or-group                  at least one child selected iff parent selected

plus cross-tree constraints `requires(a, b)` (a -> b) and `excludes(a, b)` (not (a and b)).
The translation to CNF below follows the standard encoding used throughout the SPL
analysis literature (e.g. Benavides et al. 2010; Mendonca et al. 2009); see README
Section 2 for the exact clauses and a worked example.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CNF:
    """1-indexed CNF over `n_vars` boolean variables. `clauses[i]` is a tuple of nonzero
    ints; a positive int v means the literal "var v is true", negative means negated."""

    n_vars: int
    clauses: list[tuple[int, ...]]
    var_names: list[str]                 # var_names[i] is the name of variable i+1
    name_to_var: dict[str, int]

    def var(self, name: str) -> int:
        return self.name_to_var[name]


class FeatureModel:
    """Builder for a feature model. Call the `*_child`/`*_group`/`requires_`/`excludes_`
    methods to add relations; feature names are auto-registered in first-seen order,
    which also fixes the CNF variable order returned by `to_cnf()`."""

    def __init__(self, name: str, root: str):
        self.name = name
        self.root = root
        self.features: list[str] = [root]
        self._seen: set[str] = {root}
        self.mandatory: list[tuple[str, str]] = []
        self.optional: list[tuple[str, str]] = []
        self.xor_groups: list[tuple[str, tuple[str, ...]]] = []
        self.or_groups: list[tuple[str, tuple[str, ...]]] = []
        self.requires: list[tuple[str, str]] = []
        self.excludes: list[tuple[str, str]] = []

    def _reg(self, *names: str) -> None:
        for nm in names:
            if nm not in self._seen:
                self._seen.add(nm)
                self.features.append(nm)

    def mandatory_child(self, parent: str, child: str) -> "FeatureModel":
        self._reg(parent, child); self.mandatory.append((parent, child)); return self

    def optional_child(self, parent: str, child: str) -> "FeatureModel":
        self._reg(parent, child); self.optional.append((parent, child)); return self

    def xor_group(self, parent: str, children: list[str]) -> "FeatureModel":
        ch = tuple(children); self._reg(parent, *ch); self.xor_groups.append((parent, ch)); return self

    def or_group(self, parent: str, children: list[str]) -> "FeatureModel":
        ch = tuple(children); self._reg(parent, *ch); self.or_groups.append((parent, ch)); return self

    def requires_(self, a: str, b: str) -> "FeatureModel":
        self.requires.append((a, b)); return self

    def excludes_(self, a: str, b: str) -> "FeatureModel":
        self.excludes.append((a, b)); return self

    def n_features(self) -> int:
        return len(self.features)

    def n_cross_tree_constraints(self) -> int:
        return len(self.requires) + len(self.excludes)

    def to_cnf(self) -> CNF:
        names = self.features
        var = {nm: i + 1 for i, nm in enumerate(names)}
        clauses: list[tuple[int, ...]] = [(var[self.root],)]
        for p, c in self.mandatory:
            clauses.append((-var[p], var[c]))
            clauses.append((-var[c], var[p]))
        for p, c in self.optional:
            clauses.append((-var[c], var[p]))
        for p, children in self.xor_groups:
            clauses.append((-var[p],) + tuple(var[c] for c in children))
            for c in children:
                clauses.append((-var[c], var[p]))
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    clauses.append((-var[children[i]], -var[children[j]]))
        for p, children in self.or_groups:
            clauses.append((-var[p],) + tuple(var[c] for c in children))
            for c in children:
                clauses.append((-var[c], var[p]))
        for a, b in self.requires:
            clauses.append((-var[a], var[b]))
        for a, b in self.excludes:
            clauses.append((-var[a], -var[b]))
        return CNF(n_vars=len(names), clauses=clauses, var_names=list(names), name_to_var=var)


# --------------------------------------------------------------------------------------
# DIMACS reader (for real SPLOT / FeatureIDE exports; no network access, tests use a
# local temp file only, per experiment contract rule 7)
# --------------------------------------------------------------------------------------

def read_dimacs(path: str | Path) -> CNF:
    """Read a DIMACS CNF file (`p cnf <n_vars> <n_clauses>` header, one clause per
    line terminated by 0). Feature names are unknown from bare DIMACS, so variables are
    named `v1..vn`."""
    n_vars = 0
    clauses: list[tuple[int, ...]] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p"):
            parts = line.split()
            n_vars = int(parts[2])
            continue
        lits = tuple(int(x) for x in line.split() if x != "0")
        if lits:
            clauses.append(lits)
    names = [f"v{i + 1}" for i in range(n_vars)]
    var = {nm: i + 1 for i, nm in enumerate(names)}
    return CNF(n_vars=n_vars, clauses=clauses, var_names=names, name_to_var=var)


def write_dimacs(cnf: CNF, path: str | Path) -> None:
    lines = [f"c {len(cnf.var_names)} named features", f"p cnf {cnf.n_vars} {len(cnf.clauses)}"]
    for c in cnf.clauses:
        lines.append(" ".join(map(str, c)) + " 0")
    Path(path).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------
# (a) Textbook models, hand-written. Counts are cross-checked against brute force /
# DPLL in tests/results, not asserted here (see README Section 5 for the numbers).
# --------------------------------------------------------------------------------------

def mobile_phone_model() -> FeatureModel:
    """Mobile-phone feature model in the style of Benavides, Segura & Ruiz-Cortes,
    "Automated Analysis of Feature Models 20 Years Later: A Literature Review",
    Information Systems 35(6), 2010 -- the canonical worked example in that survey.
    13 features: MobilePhone / Calls / {Basic, Video} xor / GPS / Screen /
    {BasicScreen, ColorScreen, HighResolution} xor / Media / {Camera, MP3, Radio} or,
    plus 2 cross-tree constraints."""
    fm = FeatureModel("mobile_phone", "MobilePhone")
    fm.mandatory_child("MobilePhone", "Calls")
    fm.xor_group("Calls", ["Basic", "Video"])
    fm.optional_child("MobilePhone", "GPS")
    fm.mandatory_child("MobilePhone", "Screen")
    fm.xor_group("Screen", ["BasicScreen", "ColorScreen", "HighResolution"])
    fm.optional_child("MobilePhone", "Media")
    fm.or_group("Media", ["Camera", "MP3", "Radio"])
    fm.requires_("Camera", "HighResolution")   # a decent camera needs a high-res screen
    fm.excludes_("GPS", "BasicScreen")         # GPS needs more than the basic screen
    return fm


def eshop_model() -> FeatureModel:
    """E-commerce-system feature model, ~20 features, in the style of common SPL
    textbook e-shop examples (e.g. Apel et al., "Feature-Oriented Software Product
    Lines", Springer 2013, ch. 1). Catalog / Payment / Shipping mandatory subsystems,
    optional Account / Marketing / Support, 2 cross-tree constraints."""
    fm = FeatureModel("eshop", "ECommerceSystem")
    fm.mandatory_child("ECommerceSystem", "Catalog")
    fm.or_group("Catalog", ["Search", "Browse", "Filter"])
    fm.mandatory_child("ECommerceSystem", "Payment")
    fm.xor_group("Payment", ["CreditCard", "PayPal", "BankTransfer"])
    fm.mandatory_child("ECommerceSystem", "Shipping")
    fm.xor_group("Shipping", ["Standard", "Express"])
    fm.optional_child("ECommerceSystem", "Account")
    fm.or_group("Account", ["Wishlist", "Reviews"])
    fm.optional_child("ECommerceSystem", "Marketing")
    fm.or_group("Marketing", ["Coupons", "Newsletter"])
    fm.optional_child("ECommerceSystem", "Support")
    fm.xor_group("Support", ["LiveChat", "Email"])
    fm.requires_("LiveChat", "Account")        # live chat needs a logged-in account
    fm.excludes_("BankTransfer", "Express")    # bank transfer too slow for express shipping
    return fm


def graph_product_line_model() -> FeatureModel:
    """Graph Product Line (GPL), the standard SPL benchmark from Lopez-Herrejon &
    Batory, "A Standard Problem for Evaluating Product-Line Methodologies", GCSE 2001
    (AHEAD Tool Suite). ~20 features covering graph type, weight, search algorithms and
    graph algorithms, with algorithm/weight and algorithm/directedness cross-tree
    constraints (Kruskal/Prim need weights, SCC needs a directed graph)."""
    fm = FeatureModel("gpl", "GraphProductLine")
    fm.mandatory_child("GraphProductLine", "GraphType")
    fm.xor_group("GraphType", ["Directed", "Undirected"])
    fm.mandatory_child("GraphProductLine", "Weight")
    fm.xor_group("Weight", ["Weighted", "Unweighted"])
    fm.mandatory_child("GraphProductLine", "Search")
    fm.or_group("Search", ["DFS", "BFS"])
    fm.mandatory_child("GraphProductLine", "Algorithms")
    fm.or_group("Algorithms", ["NumberOfNodes", "Connected", "Cycle", "StronglyConnected", "Kruskal", "Prim", "Shortest"])
    fm.mandatory_child("GraphProductLine", "ADT")
    fm.xor_group("ADT", ["Matrix", "AdjList"])
    fm.requires_("Kruskal", "Weighted")
    fm.requires_("Prim", "Weighted")
    fm.requires_("StronglyConnected", "Directed")
    return fm


TEXTBOOK_MODELS = {
    "mobile_phone": mobile_phone_model,
    "eshop": eshop_model,
    "gpl": graph_product_line_model,
}


# --------------------------------------------------------------------------------------
# (b) Seeded random feature-model generator: random attachment tree (like a random
# recursive tree -> low treewidth backbone) + random group typing per parent + a
# controllable fraction of cross-tree constraints (the knob the CTC-ratio sweep uses).
# --------------------------------------------------------------------------------------

def random_feature_model(n_features: int, ctc_ratio: float, seed: int, name: str | None = None) -> FeatureModel:
    """`ctc_ratio` is the number of cross-tree constraints as a fraction of
    `n_features` (e.g. 0.1 at n_features=50 -> 5 requires/excludes constraints)."""
    rng = random.Random(seed)
    root = "F0"
    fm = FeatureModel(name or f"random_n{n_features}_ctc{ctc_ratio:g}_seed{seed}", root)
    all_names = [root]
    parent_of: dict[str, str | None] = {root: None}
    for i in range(1, n_features):
        nm = f"F{i}"
        parent = rng.choice(all_names)          # random recursive tree: shallow, low width
        parent_of[nm] = parent
        all_names.append(nm)

    children_of: dict[str, list[str]] = defaultdict(list)
    for nm, p in parent_of.items():
        if p is not None:
            children_of[p].append(nm)

    for p, children in children_of.items():
        if len(children) == 1:
            c = children[0]
            (fm.mandatory_child if rng.random() < 0.4 else fm.optional_child)(p, c)
            continue
        r = rng.random()
        if r < 0.35:
            fm.xor_group(p, children)
        elif r < 0.65:
            fm.or_group(p, children)
        else:
            for c in children:
                (fm.mandatory_child if rng.random() < 0.4 else fm.optional_child)(p, c)

    n_ctc = round(ctc_ratio * n_features)
    non_root = all_names[1:]
    used_pairs: set[tuple[str, str]] = set()
    attempts = 0
    while len(used_pairs) < n_ctc and attempts < 20 * max(n_ctc, 1) + 100 and len(non_root) >= 2:
        attempts += 1
        a, b = rng.sample(non_root, 2)
        if parent_of.get(a) == b or parent_of.get(b) == a:
            continue  # already directly related in the tree; skip redundant constraint
        key = (a, b) if a < b else (b, a)
        if key in used_pairs:
            continue
        used_pairs.add(key)
        if rng.random() < 0.7:
            fm.requires_(a, b)
        else:
            fm.excludes_(a, b)
    return fm
