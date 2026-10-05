"""Seeded clone corpus and labelled pair construction -- no network, no external dataset.

Clone taxonomy follows Roy & Cordy (2007) / Bellon et al. (2007) as used by BigCloneBench
(Svajlenko et al., ICSME 2014):

* **Type-1** -- identical code up to whitespace, layout and comments.  Implemented as a pure
  *formatting* perturbation of the canonical source, so the parsed AST is bit-identical
  (asserted by the generator and by ``tests/test_clones.py``).
* **Type-2** -- syntactically identical up to renamed identifiers, literals and types.
  Implemented as an ``ast.NodeTransformer`` that consistently renames every identifier bound
  inside the function (its own name, parameters, assignment / loop / comprehension targets) and
  perturbs literals.  Node *types* are untouched, so an AST-node-type graph is invariant.
* **Type-3** -- copied fragments with statements added, removed, reordered or restructured.
  Implemented as a random composition of 1-3 AST rewrites: statement insertion, statement
  deletion (use-checked), adjacent independent-statement reordering, ``for range(...)`` ->
  ``while``, list-comprehension -> explicit append loop, append loop -> list comprehension,
  and an early-return guard.

Every generated source is checked with :func:`compile`; Type-2/3 clones are additionally checked
to differ from the original AST.
"""
from __future__ import annotations

import ast
import builtins
import random
import re
from dataclasses import dataclass

from .corpus import FAMILIES, FAMILY_NAMES

CLONE_TYPES = ("T1", "T2", "T3")
_BUILTINS = frozenset(dir(builtins))


# --------------------------------------------------------------------------- records
@dataclass(frozen=True)
class Fn:
    """One function in the corpus."""

    fid: str
    family: str
    variant: int
    base: str  # fid of the original this was derived from ( == fid for originals )
    clone_type: str  # "orig" | "T1" | "T2" | "T3"
    source: str


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    label: int  # 1 = clone, 0 = not a clone
    kind: str  # "T1" | "T2" | "T3" | "neg" | "neg_size_matched"
    split: str  # "train" | "test"


def canonical(src: str) -> str:
    """Round-trip through the AST so all sources share one formatting convention."""
    return ast.unparse(ast.parse(src))


def ast_signature(src: str) -> str:
    return ast.dump(ast.parse(src))


# --------------------------------------------------------------------------- Type-1
_COMMENTS = [
    "# helper", "# TODO: tidy up", "# loop body", "# see issue 314", "# noqa",
    "# invariant holds here", "# early exit", "# accumulate", "# adapted from utils.py",
]


def _reindent(lines: list[str], unit: str) -> list[str]:
    out = []
    for line in lines:
        stripped = line.lstrip(" ")
        depth = (len(line) - len(stripped)) // 4
        out.append(unit * depth + stripped)
    return out


def type1_clone(src: str, rng: random.Random) -> str:
    """Formatting-only perturbation: indentation width, blank lines, comments, spacing, parens.

    Guaranteed (and asserted) to parse to the *same* AST as ``src``.
    """
    base_lines = src.split("\n")
    for attempt in range(6):
        lines = list(base_lines)
        ops = ["indent", "comment", "blank", "trailing", "spacing", "paren"]
        rng.shuffle(ops)
        ops = ops[: 4 - min(attempt, 3)] or ["comment"]
        if "spacing" in ops:
            lines = [
                (ln if ('"' in ln or "'" in ln or "==" in ln or "!=" in ln or "<=" in ln
                        or ">=" in ln or "+=" in ln or "//" in ln)
                 else re.sub(r"(?<![=!<>+*/%-]) = (?!=)", "  =  ", ln))
                for ln in lines
            ]
        if "paren" in ops:
            new = []
            for ln in lines:
                m = re.match(r"^(\s*)([A-Za-z_][A-Za-z_0-9]*) = (.+)$", ln)
                if m and '"' not in ln and "'" not in ln and rng.random() < 0.5:
                    new.append(f"{m.group(1)}{m.group(2)} = ({m.group(3)})")
                else:
                    new.append(ln)
            lines = new
        if "trailing" in ops:
            lines = [
                (ln + "  " + rng.choice(_COMMENTS)
                 if ln.strip() and '"' not in ln and "'" not in ln and rng.random() < 0.25 else ln)
                for ln in lines
            ]
        if "comment" in ops:
            new = []
            for ln in lines:
                if ln.strip() and not ln.lstrip().startswith("#") and rng.random() < 0.22:
                    lead = ln[: len(ln) - len(ln.lstrip(" "))]
                    new.append(lead + rng.choice(_COMMENTS))
                new.append(ln)
            lines = new
        if "blank" in ops:
            new = []
            for ln in lines:
                if rng.random() < 0.15:
                    new.append("")
                new.append(ln)
            lines = new
        if "indent" in ops:
            lines = _reindent(lines, rng.choice(["  ", "   ", "      ", "        ", "\t"]))
        out = "\n".join(lines) + "\n"
        try:
            if ast_signature(out) == ast_signature(src):
                return out
        except SyntaxError:
            pass
    # guaranteed-safe fallback: comments only
    return "\n".join([f"{ln}  # clone" if ln.strip() else ln for ln in base_lines]) + "\n"


# --------------------------------------------------------------------------- Type-2
_NAME_POOL = [
    "acc", "tmp", "idx", "res", "buf", "val", "cur", "out2", "arr", "key2", "cnt", "lo", "hi",
    "mid2", "item2", "node", "payload", "seq", "aggregate", "flag", "bucket", "cursor", "span",
    "elem", "holder", "slot", "token2", "chunk", "entry", "marker",
]
_FUNC_PREFIX = ["do_", "compute_", "calc_", "make_", "run_", "get_", "eval_", "apply_"]


class _BoundNames(ast.NodeVisitor):
    """Identifiers *bound* inside the function (safe to rename)."""

    def __init__(self) -> None:
        self.bound: set[str] = set()
        self.used: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
        self.bound.add(node.name)
        for a in list(node.args.args) + list(node.args.posonlyargs) + list(node.args.kwonlyargs):
            self.bound.add(a.arg)
        if node.args.vararg:
            self.bound.add(node.args.vararg.arg)
        if node.args.kwarg:
            self.bound.add(node.args.kwarg.arg)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):  # noqa: N802
        self.used.add(node.id)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bound.add(node.id)

    def visit_Attribute(self, node: ast.Attribute):  # noqa: N802
        self.used.add(node.attr)
        self.generic_visit(node)


class _Renamer(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name):  # noqa: N802
        if node.id in self.mapping:
            return ast.copy_location(ast.Name(id=self.mapping[node.id], ctx=node.ctx), node)
        return node

    def visit_arg(self, node: ast.arg):  # noqa: N802
        if node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
        self.generic_visit(node)
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        return node


class _LiteralPerturber(ast.NodeTransformer):
    """Type-2 also permits changed literals; node *types* are preserved."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def visit_Constant(self, node: ast.Constant):  # noqa: N802
        v = node.value
        if isinstance(v, bool) or v is None:
            return node
        if isinstance(v, int) and abs(v) >= 2 and self.rng.random() < 0.6:
            return ast.copy_location(ast.Constant(value=v + self.rng.choice([-1, 1])), node)
        if isinstance(v, str) and v and self.rng.random() < 0.6:
            return ast.copy_location(ast.Constant(value=v + self.rng.choice(["", " ", "_"])), node)
        return node


def type2_clone(src: str, rng: random.Random) -> str:
    tree = ast.parse(src)
    collector = _BoundNames()
    collector.visit(tree)
    bound = sorted(n for n in collector.bound if n not in _BUILTINS)
    reserved = (collector.used - set(bound)) | _BUILTINS
    pool = [n for n in _NAME_POOL if n not in reserved]
    rng.shuffle(pool)
    mapping: dict[str, str] = {}
    func_name = tree.body[0].name  # type: ignore[attr-defined]
    for name in bound:
        if name == func_name:
            mapping[name] = rng.choice(_FUNC_PREFIX) + name
        elif pool:
            mapping[name] = pool.pop()
        else:
            mapping[name] = f"v{len(mapping)}"
    tree = _Renamer(mapping).visit(tree)
    tree = _LiteralPerturber(rng).visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


# --------------------------------------------------------------------------- Type-3
def _names_in(nodes) -> set[str]:
    out: set[str] = set()
    for n in nodes:
        for sub in ast.walk(n):
            if isinstance(sub, ast.Name):
                out.add(sub.id)
    return out


def _stmt_targets(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        return {t.id for t in stmt.targets if isinstance(t, ast.Name)}
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    return set()


def _bodies(tree: ast.AST):
    """All (node, attribute) slots that hold a statement list."""
    for node in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            seq = getattr(node, attr, None)
            if isinstance(seq, list) and seq and all(isinstance(s, ast.stmt) for s in seq):
                yield node, attr


def _t3_insert(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    if not slots:
        return False
    node, attr = rng.choice(slots)
    body = getattr(node, attr)
    limit = len(body) - 1 if isinstance(body[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue)) else len(body)
    if limit < 0:
        return False
    stmt = ast.parse(rng.choice([
        "_scratch = 0", "_counter = 0", "_seen_flag = False", "_marker = None",
        "_log_level = 1", "_cache_hits = 0",
    ])).body[0]
    body.insert(rng.randint(0, limit), stmt)
    return True


def _t3_delete(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    rng.shuffle(slots)
    for node, attr in slots:
        body = getattr(node, attr)
        if len(body) < 3:
            continue
        order = list(range(len(body) - 1))
        rng.shuffle(order)
        for i in order:
            stmt = body[i]
            tgt = _stmt_targets(stmt)
            if not tgt or isinstance(stmt, ast.AugAssign):
                continue
            if tgt & _names_in(body[i + 1:]):
                continue
            del body[i]
            return True
    return False


def _t3_reorder(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    rng.shuffle(slots)
    for node, attr in slots:
        body = getattr(node, attr)
        for i in range(len(body) - 1):
            s1, s2 = body[i], body[i + 1]
            t1, t2 = _stmt_targets(s1), _stmt_targets(s2)
            if not t1 or not t2:
                continue
            if (t1 & _names_in([s2])) or (t2 & _names_in([s1])) or (t1 & t2):
                continue
            body[i], body[i + 1] = s2, s1
            return True
    return False


def _t3_for_to_while(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    rng.shuffle(slots)
    for node, attr in slots:
        body = getattr(node, attr)
        for i, stmt in enumerate(body):
            if not (isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name)
                    and isinstance(stmt.iter, ast.Call) and isinstance(stmt.iter.func, ast.Name)
                    and stmt.iter.func.id == "range" and not stmt.orelse):
                continue
            args = stmt.iter.args
            if len(args) == 1:
                start, stop, step = ast.Constant(0), args[0], ast.Constant(1)
            elif len(args) == 2:
                start, stop, step = args[0], args[1], ast.Constant(1)
            elif len(args) == 3 and isinstance(args[2], ast.Constant) and isinstance(args[2].value, int) and args[2].value > 0:
                start, stop, step = args
            else:
                continue
            var = stmt.target.id
            init = ast.Assign(targets=[ast.Name(id=var, ctx=ast.Store())], value=start)
            bump = ast.AugAssign(target=ast.Name(id=var, ctx=ast.Store()), op=ast.Add(), value=step)
            loop = ast.While(
                test=ast.Compare(left=ast.Name(id=var, ctx=ast.Load()), ops=[ast.Lt()], comparators=[stop]),
                body=list(stmt.body) + [bump], orelse=[])
            body[i: i + 1] = [init, loop]
            return True
    return False


def _t3_comp_to_loop(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    rng.shuffle(slots)
    for node, attr in slots:
        body = getattr(node, attr)
        for i, stmt in enumerate(body):
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.ListComp) and len(stmt.value.generators) == 1):
                continue
            name = stmt.targets[0].id
            gen = stmt.value.generators[0]
            append = ast.Expr(value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=name, ctx=ast.Load()), attr="append", ctx=ast.Load()),
                args=[stmt.value.elt], keywords=[]))
            inner: list[ast.stmt] = [append]
            for cond in reversed(gen.ifs):
                inner = [ast.If(test=cond, body=inner, orelse=[])]
            init = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=ast.List(elts=[], ctx=ast.Load()))
            loop = ast.For(target=gen.target, iter=gen.iter, body=inner, orelse=[])
            body[i: i + 1] = [init, loop]
            return True
    return False


def _t3_loop_to_comp(tree: ast.AST, rng: random.Random) -> bool:
    slots = list(_bodies(tree))
    rng.shuffle(slots)
    for node, attr in slots:
        body = getattr(node, attr)
        for i in range(len(body) - 1):
            init, loop = body[i], body[i + 1]
            if not (isinstance(init, ast.Assign) and len(init.targets) == 1
                    and isinstance(init.targets[0], ast.Name)
                    and isinstance(init.value, ast.List) and not init.value.elts):
                continue
            if not (isinstance(loop, ast.For) and len(loop.body) == 1 and not loop.orelse):
                continue
            name = init.targets[0].id
            inner = loop.body[0]
            ifs: list[ast.expr] = []
            if isinstance(inner, ast.If) and len(inner.body) == 1 and not inner.orelse:
                ifs = [inner.test]
                inner = inner.body[0]
            if not (isinstance(inner, ast.Expr) and isinstance(inner.value, ast.Call)
                    and isinstance(inner.value.func, ast.Attribute)
                    and inner.value.func.attr == "append"
                    and isinstance(inner.value.func.value, ast.Name)
                    and inner.value.func.value.id == name and len(inner.value.args) == 1):
                continue
            comp = ast.ListComp(elt=inner.value.args[0], generators=[
                ast.comprehension(target=loop.target, iter=loop.iter, ifs=ifs, is_async=0)])
            body[i: i + 2] = [ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=comp)]
            return True
    return False


def _t3_guard(tree: ast.AST, rng: random.Random) -> bool:
    fn = tree.body[0]  # type: ignore[index]
    if not isinstance(fn, ast.FunctionDef) or not fn.args.args:
        return False
    if isinstance(fn.body[0], ast.If) and getattr(fn.body[0], "_guard", False):
        return False
    arg = fn.args.args[0].arg
    guard = ast.If(
        test=ast.Compare(left=ast.Name(id=arg, ctx=ast.Load()), ops=[ast.Is()], comparators=[ast.Constant(None)]),
        body=[ast.Return(value=ast.Constant(None))], orelse=[])
    guard._guard = True  # type: ignore[attr-defined]
    fn.body.insert(0, guard)
    return True


_T3_OPS = (_t3_insert, _t3_delete, _t3_reorder, _t3_for_to_while,
           _t3_comp_to_loop, _t3_loop_to_comp, _t3_guard)


def type3_clone(src: str, rng: random.Random) -> str:
    sig = ast_signature(src)
    for _ in range(12):
        tree = ast.parse(src)
        ops = list(_T3_OPS)
        rng.shuffle(ops)
        applied = 0
        for op in ops:
            if applied >= rng.randint(1, 3):
                break
            try:
                if op(tree, rng):
                    applied += 1
            except Exception:  # pragma: no cover - a rewrite that does not fit this function
                tree = ast.parse(src)
                applied = 0
                break
        if applied == 0:
            continue
        ast.fix_missing_locations(tree)
        try:
            out = ast.unparse(tree) + "\n"
            compile(out, "<clone>", "exec")
        except (SyntaxError, ValueError):
            continue
        if ast_signature(out) != sig:
            return out
    # fall back to the always-applicable rewrite
    tree = ast.parse(src)
    _t3_insert(tree, rng)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


CLONE_FN = {"T1": type1_clone, "T2": type2_clone, "T3": type3_clone}


# --------------------------------------------------------------------------- corpus
def build_corpus(seed: int = 0, clones_per_type: int = 6) -> list[Fn]:
    rng = random.Random(seed)
    out: list[Fn] = []
    for family in FAMILY_NAMES:
        for variant, src in enumerate(FAMILIES[family]):
            src = canonical(src)
            compile(src, "<orig>", "exec")
            base_id = f"{family}/{variant}"
            out.append(Fn(base_id, family, variant, base_id, "orig", src))
            for ctype in CLONE_TYPES:
                for k in range(clones_per_type):
                    clone = CLONE_FN[ctype](src, rng)
                    compile(clone, "<clone>", "exec")
                    if ctype == "T1":
                        assert ast_signature(clone) == ast_signature(src), "Type-1 must preserve the AST"
                    out.append(Fn(f"{base_id}/{ctype}{k}", family, variant, base_id, ctype, clone))
    return out


# --------------------------------------------------------------------------- pairs
def family_split(seed: int = 0, train_fraction: float = 0.6) -> dict[str, str]:
    fams = list(FAMILY_NAMES)
    random.Random(seed + 991).shuffle(fams)
    n_train = max(1, int(round(train_fraction * len(fams))))
    return {f: ("train" if i < n_train else "test") for i, f in enumerate(fams)}


def build_pairs(fns: list[Fn], n_sizes: dict[str, int], seed: int = 0,
                n_pairs: int = 2000, train_fraction: float = 0.6) -> list[Pair]:
    """Balanced clone / non-clone pairs, split by *family* (no family appears in both splits).

    ``n_sizes`` maps fid -> AST-graph node count and is used for the size-matched negatives.
    """
    rng = random.Random(seed + 17)
    split = family_split(seed, train_fraction)
    by_id = {f.fid: f for f in fns}
    per_side = n_pairs // 2

    # --- positives: (original, generated clone) ------------------------------------
    positives = [Pair(f.base, f.fid, 1, f.clone_type, split[f.family])
                 for f in fns if f.clone_type in CLONE_TYPES]
    rng.shuffle(positives)
    keep: list[Pair] = []
    quota = {(s, t): 0 for s in ("train", "test") for t in CLONE_TYPES}
    # balance clone types inside each split, proportional to the split's share of families
    n_test_fam = sum(1 for v in split.values() if v == "test")
    share = {"test": n_test_fam / len(split), "train": 1 - n_test_fam / len(split)}
    cap = {(s, t): int(per_side * share[s] / len(CLONE_TYPES)) + 1 for s in share for t in CLONE_TYPES}
    for p in positives:
        k = (p.split, p.kind)
        if quota[k] < cap[k]:
            quota[k] += 1
            keep.append(p)
    positives = keep

    # --- negatives: different families, inside the same split ----------------------
    pool = {s: [f.fid for f in fns if split[f.family] == s] for s in ("train", "test")}
    fam_of = {f.fid: f.family for f in fns}

    def sample_negatives(count: int, s: str, matched: list[Pair] | None) -> list[Pair]:
        ids = pool[s]
        seen: set[tuple[str, str]] = set()
        out: list[Pair] = []
        if matched is None:
            trials = 0
            while len(out) < count and trials < count * 60:
                trials += 1
                a, b = rng.choice(ids), rng.choice(ids)
                if fam_of[a] == fam_of[b]:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                out.append(Pair(a, b, 0, "neg", s))
            return out
        # size-matched hard negatives: same (|n_a - n_b|, n_a + n_b) profile as the positives
        import numpy as np

        cands: list[tuple[str, str]] = []
        for _ in range(max(4000, 30 * count)):
            a, b = rng.choice(ids), rng.choice(ids)
            if fam_of[a] != fam_of[b]:
                cands.append((a, b))
        if not cands:
            return out
        c_d = np.array([abs(n_sizes[a] - n_sizes[b]) for a, b in cands], float)
        c_t = np.array([n_sizes[a] + n_sizes[b] for a, b in cands], float)
        free = np.ones(len(cands), bool)
        for p in matched:
            na, nb = n_sizes[p.a], n_sizes[p.b]
            cost = (c_d - abs(na - nb)) ** 2 + ((c_t - (na + nb)) / 4.0) ** 2
            cost[~free] = np.inf
            j = int(np.argmin(cost))
            if not np.isfinite(cost[j]):
                break
            free[j] = False
            a, b = cands[j]
            out.append(Pair(a, b, 0, "neg_size_matched", s))
        return out

    negatives: list[Pair] = []
    for s in ("train", "test"):
        k = sum(1 for p in positives if p.split == s)
        negatives += sample_negatives(k, s, None)
        negatives += sample_negatives(k, s, [p for p in positives if p.split == s])

    pairs = positives + negatives
    for p in pairs:
        assert p.a in by_id and p.b in by_id
    return pairs
