"""Interference graphs from CPython bytecode liveness + synthetic controls.

No LLVM, no external corpus: the ~40 functions in `CORPUS` below are written by hand in this
module, `compile()`d from their own source, and analysed with `dis.get_instructions`.

Pipeline (`interference_graph`):
  1. `dis.get_instructions(code)` -> instruction list; each instruction is reduced to an ordered
     list of micro-ops over *local* variables.  CPython 3.12/3.13 super-instructions are expanded:
       LOAD_FAST / LOAD_FAST_CHECK / LOAD_FAST_AND_CLEAR -> [use v]
       LOAD_FAST_LOAD_FAST                               -> [use a, use b]
       STORE_FAST                                        -> [def v]
       STORE_FAST_STORE_FAST                             -> [def a, def b]
       STORE_FAST_LOAD_FAST                              -> [def a, use b]
       DELETE_FAST                                       -> [kill v]
  2. CFG over instruction indices: fall-through unless the opcode is an unconditional jump or a
     terminator; plus an edge to `instr.jump_target` when the instruction has one.
  3. Backward liveness to a fixpoint: live_out[i] = U_{s in succ(i)} live_in[s],
     live_in[i] = (live_out[i] \ defs_i) U uses_i, micro-ops applied in reverse order.
  4. Interference edges: a clique over live_in[i] and over live_out[i] for every i ("locals live at
     the same program point"), an edge (d, u) for every def d at i and every u in live_out[i]
     (Chaitin 1982: a definition interferes with everything live across it), and a clique over the
     parameters (all simultaneously live at entry).  Nodes = all `co_varnames`, so a local that is
     written but never read stays in the graph as an isolated node.
  5. Loop depth: every backward jump (target offset <= source offset) spans the interval
     [target, source]; depth(i) = number of intervals containing i.  Spill-cost proxy
       w_v = [v is a parameter] + sum over reference sites r of v of (1 + depth(r)),
     i.e. "uses x (1 + loop depth)" summed per site (Chaitin's 10^depth is steeper; see README §6).

Try/except is avoided in the corpus so that the zero-cost exception table plays no role in the CFG.
"""
from __future__ import annotations

import dis
import inspect
import textwrap
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

# ------------------------------------------------------------------ bytecode plumbing

_USE1 = {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR", "LOAD_FAST_BORROW"}
_DEF1 = {"STORE_FAST"}
_KILL1 = {"DELETE_FAST"}
_USE2 = {"LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"}
_DEF2 = {"STORE_FAST_STORE_FAST"}
_DEF_USE = {"STORE_FAST_LOAD_FAST"}
_UNCOND_JUMP = {"JUMP_FORWARD", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT", "JUMP"}
_TERMINATE = {"RETURN_VALUE", "RETURN_CONST", "RETURN_GENERATOR", "RAISE_VARARGS", "RERAISE"}


def micro_ops(ins) -> list[tuple[str, str]]:
    """Ordered ('use'|'def'|'kill', local name) list for one instruction."""
    op = ins.opname
    if op in _USE1:
        return [("use", ins.argval)]
    if op in _DEF1:
        return [("def", ins.argval)]
    if op in _KILL1:
        return [("kill", ins.argval)]
    if op in _USE2:
        return [("use", ins.argval[0]), ("use", ins.argval[1])]
    if op in _DEF2:
        return [("def", ins.argval[0]), ("def", ins.argval[1])]
    if op in _DEF_USE:
        return [("def", ins.argval[0]), ("use", ins.argval[1])]
    return []


def build_cfg(instrs) -> list[list[int]]:
    idx_of = {ins.offset: i for i, ins in enumerate(instrs)}
    succ: list[list[int]] = []
    for i, ins in enumerate(instrs):
        s: list[int] = []
        tgt = getattr(ins, "jump_target", None)
        if tgt is not None and tgt in idx_of:
            s.append(idx_of[tgt])
        if ins.opname not in _UNCOND_JUMP and ins.opname not in _TERMINATE and i + 1 < len(instrs):
            s.append(i + 1)
        succ.append(sorted(set(s)))
    return succ


def loop_depths(instrs) -> list[int]:
    idx_of = {ins.offset: i for i, ins in enumerate(instrs)}
    spans = []
    for i, ins in enumerate(instrs):
        tgt = getattr(ins, "jump_target", None)
        if tgt is not None and tgt in idx_of and idx_of[tgt] <= i:
            spans.append((idx_of[tgt], i))
    return [sum(1 for a, b in spans if a <= i <= b) for i in range(len(instrs))]


def liveness(instrs, succ) -> tuple[list[set[str]], list[set[str]]]:
    n = len(instrs)
    ops = [micro_ops(ins) for ins in instrs]
    live_in = [set() for _ in range(n)]
    live_out = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            out = set()
            for s in succ[i]:
                out |= live_in[s]
            live = set(out)
            for kind, name in reversed(ops[i]):
                if kind in ("def", "kill"):
                    live.discard(name)
                else:
                    live.add(name)
            if live != live_in[i] or out != live_out[i]:
                live_in[i], live_out[i] = live, out
                changed = True
    return live_in, live_out


# ------------------------------------------------------------------ graphs

@dataclass
class Instance:
    name: str
    graph: nx.Graph
    kind: str                      # "bytecode" | "chordal" | "random"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def weights(self) -> dict:
        return {v: float(d["weight"]) for v, d in self.graph.nodes(data=True)}


def _code_of(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    ns: dict = {}
    exec(compile(src, f"<corpus:{fn.__name__}>", "exec"), ns)      # noqa: S102 - our own source
    return ns[fn.__name__].__code__


def interference_graph(fn) -> Instance:
    code = _code_of(fn)
    instrs = list(dis.get_instructions(code))
    succ = build_cfg(instrs)
    live_in, live_out = liveness(instrs, succ)
    depth = loop_depths(instrs)
    locals_ = list(code.co_varnames)
    params = locals_[: code.co_argcount + code.co_kwonlyargcount]

    G = nx.Graph()
    G.add_nodes_from(locals_)
    def clique(S):
        S = [v for v in S if v in G]
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                G.add_edge(S[a], S[b])
    clique(params)                                   # all parameters coexist at entry
    w = {v: 0.0 for v in locals_}
    for v in params:
        w[v] += 1.0
    for i, ins in enumerate(instrs):
        clique(live_in[i])
        clique(live_out[i])
        for kind, name in micro_ops(ins):
            if kind == "kill":
                continue
            w[name] += 1.0 + depth[i]
            if kind == "def":
                for u in live_out[i]:
                    if u != name:
                        G.add_edge(name, u)
    nx.set_node_attributes(G, w, "weight")
    meta = {"n_instructions": len(instrs), "max_loop_depth": max(depth, default=0),
            "n_params": len(params), "n_isolated": sum(1 for v in G if G.degree(v) == 0)}
    return Instance(fn.__name__, G, "bytecode", meta)


def interval_graph(n: int, rng: np.random.Generator, span: float = 0.25) -> Instance:
    """Random interval graph = live ranges on a straight-line program.  Interval graphs are chordal,
    which is exactly the structure an SSA-form program's interference graph has (Hack & Goos 2006)."""
    starts = rng.uniform(0, 1, n)
    lens = rng.uniform(0.02, span, n)
    G = nx.Graph()
    for i in range(n):
        G.add_node(f"v{i}", weight=float(rng.integers(1, 12)))
    for i in range(n):
        for j in range(i + 1, n):
            if starts[i] < starts[j] + lens[j] and starts[j] < starts[i] + lens[i]:
                G.add_edge(f"v{i}", f"v{j}")
    return Instance(f"interval-{n}", G, "chordal", {"span": span})


def random_graph(n: int, m: int, rng: np.random.Generator) -> Instance:
    """G(n, m) control with the node count and edge count of a matched real graph."""
    m = min(m, n * (n - 1) // 2)
    G = nx.gnm_random_graph(n, m, seed=int(rng.integers(1 << 31)))
    G = nx.relabel_nodes(G, {i: f"v{i}" for i in G})
    for v in G:
        G.nodes[v]["weight"] = float(rng.integers(1, 12))
    return Instance(f"random-{n}-{m}", G, "random", {})


def graph_stats(inst: Instance) -> dict:
    G = inst.graph
    degs = [d for _, d in G.degree()]
    clique, _ = nx.max_weight_clique(G, weight=None)
    return {"n": G.number_of_nodes(), "m": G.number_of_edges(),
            "mean_degree": float(np.mean(degs)) if degs else 0.0,
            "max_degree": int(max(degs, default=0)),
            "isolated_frac": float(np.mean([d == 0 for d in degs])) if degs else 0.0,
            "clique_number": len(clique),
            "is_chordal": bool(nx.is_chordal(G)),
            "density": float(nx.density(G)) if G.number_of_nodes() > 1 else 0.0,
            "total_weight": float(sum(d["weight"] for _, d in G.nodes(data=True)))}


# ================================================================== the corpus
# 42 hand-written functions (6-24 locals each).  Ordinary code: sorting, parsing, numerics,
# graph algorithms, systems plumbing.  No try/except (see module docstring).

def bubble_sort(items):
    data = list(items)
    n = len(data)
    swaps = 0
    for i in range(n):
        done = True
        for j in range(n - i - 1):
            a = data[j]
            b = data[j + 1]
            if a > b:
                data[j] = b
                data[j + 1] = a
                swaps += 1
                done = False
        if done:
            break
    return data, swaps


def binary_search(arr, target):
    lo = 0
    hi = len(arr) - 1
    found = -1
    steps = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        probe = arr[mid]
        steps += 1
        if probe == target:
            found = mid
            break
        if probe < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return found, steps


def gcd_lcm(a, b):
    x = a
    y = b
    while y:
        r = x % y
        x = y
        y = r
    g = x
    prod = a * b
    lcm = prod // g if g else 0
    return g, lcm


def matrix_multiply(A, B):
    rows = len(A)
    inner = len(B)
    cols = len(B[0])
    out = []
    for i in range(rows):
        row = A[i]
        acc = []
        for j in range(cols):
            total = 0
            for k in range(inner):
                total += row[k] * B[k][j]
            acc.append(total)
        out.append(acc)
    return out


def run_length_encode(s):
    out = []
    prev = None
    count = 0
    total = 0
    for ch in s:
        if ch == prev:
            count += 1
        else:
            if prev is not None:
                out.append((prev, count))
                total += count
            prev = ch
            count = 1
    if prev is not None:
        out.append((prev, count))
        total += count
    return out, total


def word_frequencies(text, stop):
    freq = {}
    word = ""
    total = 0
    skipped = 0
    for ch in text:
        if ch.isalpha():
            word += ch.lower()
        elif word:
            if word in stop:
                skipped += 1
            else:
                freq[word] = freq.get(word, 0) + 1
                total += 1
            word = ""
    if word and word not in stop:
        freq[word] = freq.get(word, 0) + 1
        total += 1
    return freq, total, skipped


def dot_product_normalized(u, v):
    dot = 0.0
    nu = 0.0
    nv = 0.0
    n = len(u)
    for i in range(n):
        a = u[i]
        b = v[i]
        dot += a * b
        nu += a * a
        nv += b * b
    denom = (nu * nv) ** 0.5
    cos = dot / denom if denom else 0.0
    return cos, dot, denom


def parse_ini(lines):
    sections = {}
    current = "default"
    errors = 0
    count = 0
    for raw in lines:
        line = raw.strip()
        if not line or line[0] == "#":
            continue
        if line[0] == "[":
            current = line[1:-1]
            sections[current] = {}
        else:
            pos = line.find("=")
            if pos < 0:
                errors += 1
                continue
            key = line[:pos].strip()
            val = line[pos + 1:].strip()
            bucket = sections.setdefault(current, {})
            bucket[key] = val
            count += 1
    return sections, count, errors


def csv_split(line, sep, quote):
    fields = []
    buf = ""
    inside = False
    i = 0
    n = len(line)
    quoted = 0
    while i < n:
        ch = line[i]
        if ch == quote:
            inside = not inside
            quoted += 1
        elif ch == sep and not inside:
            fields.append(buf)
            buf = ""
        else:
            buf += ch
        i += 1
    fields.append(buf)
    return fields, quoted


def levenshtein(a, b):
    la = len(a)
    lb = len(b)
    prev = list(range(lb + 1))
    cur = [0] * (lb + 1)
    for i in range(1, la + 1):
        cur[0] = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            sub = prev[j - 1] + cost
            best = dele if dele < ins else ins
            cur[j] = best if best < sub else sub
        prev = list(cur)
    return prev[lb]


def quickselect(arr, k):
    data = list(arr)
    lo = 0
    hi = len(data) - 1
    while lo < hi:
        pivot = data[hi]
        store = lo
        for i in range(lo, hi):
            if data[i] < pivot:
                tmp = data[i]
                data[i] = data[store]
                data[store] = tmp
                store += 1
        data[hi] = data[store]
        data[store] = pivot
        if store == k:
            break
        if store < k:
            lo = store + 1
        else:
            hi = store - 1
    return data[k]


def merge_sorted(a, b):
    out = []
    i = 0
    j = 0
    na = len(a)
    nb = len(b)
    ties = 0
    while i < na and j < nb:
        x = a[i]
        y = b[j]
        if x < y:
            out.append(x)
            i += 1
        else:
            if x == y:
                ties += 1
            out.append(y)
            j += 1
    while i < na:
        out.append(a[i])
        i += 1
    while j < nb:
        out.append(b[j])
        j += 1
    return out, ties


def histogram_equalize(pixels, levels):
    hist = [0] * levels
    total = 0
    for p in pixels:
        hist[p] += 1
        total += 1
    cdf = [0] * levels
    acc = 0
    for i in range(levels):
        acc += hist[i]
        cdf[i] = acc
    scale = (levels - 1) / total if total else 0
    out = []
    for p in pixels:
        out.append(int(cdf[p] * scale))
    return out, hist


def moving_average(xs, window):
    out = []
    acc = 0.0
    n = len(xs)
    peak = 0.0
    for i in range(n):
        acc += xs[i]
        if i >= window:
            acc -= xs[i - window]
        size = window if i >= window else i + 1
        avg = acc / size
        if avg > peak:
            peak = avg
        out.append(avg)
    return out, peak


def crc32_update(data, crc, poly):
    reg = crc ^ 0xFFFFFFFF
    count = 0
    for byte in data:
        reg = reg ^ byte
        for _ in range(8):
            low = reg & 1
            reg = reg >> 1
            if low:
                reg = reg ^ poly
        count += 1
    out = reg ^ 0xFFFFFFFF
    return out, count


def base64_encode_chunk(data, table):
    out = ""
    i = 0
    n = len(data)
    pad = 0
    while i < n:
        b0 = data[i]
        b1 = data[i + 1] if i + 1 < n else 0
        b2 = data[i + 2] if i + 2 < n else 0
        if i + 1 >= n:
            pad = 2
        elif i + 2 >= n:
            pad = 1
        triple = (b0 << 16) | (b1 << 8) | b2
        out += table[(triple >> 18) & 63]
        out += table[(triple >> 12) & 63]
        out += table[(triple >> 6) & 63]
        out += table[triple & 63]
        i += 3
    return out, pad


def tokenize_expr(src, ops):
    tokens = []
    num = ""
    ident = ""
    depth = 0
    bad = 0
    for ch in src:
        if ch.isdigit():
            num += ch
        else:
            if num:
                tokens.append(("num", num))
                num = ""
            if ch.isalpha():
                ident += ch
                continue
            if ident:
                tokens.append(("id", ident))
                ident = ""
            if ch == "(":
                depth += 1
                tokens.append(("lp", ch))
            elif ch == ")":
                depth -= 1
                tokens.append(("rp", ch))
            elif ch in ops:
                tokens.append(("op", ch))
            elif not ch.isspace():
                bad += 1
    return tokens, depth, bad


def eval_rpn(tokens):
    stack = []
    errors = 0
    steps = 0
    for tok in tokens:
        if tok == "+" or tok == "*" or tok == "-":
            if len(stack) < 2:
                errors += 1
                continue
            rhs = stack.pop()
            lhs = stack.pop()
            if tok == "+":
                val = lhs + rhs
            elif tok == "-":
                val = lhs - rhs
            else:
                val = lhs * rhs
            stack.append(val)
            steps += 1
        else:
            stack.append(int(tok))
    top = stack[-1] if stack else 0
    return top, errors, steps


def shunting_yard(tokens, prec):
    out = []
    ops = []
    mismatched = 0
    for tok in tokens:
        if tok in prec:
            p = prec[tok]
            while ops:
                top = ops[-1]
                q = prec.get(top, -1)
                if q < p:
                    break
                out.append(ops.pop())
            ops.append(tok)
        elif tok == "(":
            ops.append(tok)
        elif tok == ")":
            closed = False
            while ops:
                top = ops.pop()
                if top == "(":
                    closed = True
                    break
                out.append(top)
            if not closed:
                mismatched += 1
        else:
            out.append(tok)
    while ops:
        out.append(ops.pop())
    return out, mismatched


def bfs_shortest(adj, src, dst):
    dist = {src: 0}
    queue = [src]
    head = 0
    visited = 0
    found = -1
    while head < len(queue):
        node = queue[head]
        head += 1
        visited += 1
        d = dist[node]
        if node == dst:
            found = d
            break
        for nb in adj.get(node, ()):
            if nb not in dist:
                dist[nb] = d + 1
                queue.append(nb)
    return found, visited, dist


def dijkstra_dense(w, src):
    n = len(w)
    dist = [float("inf")] * n
    seen = [False] * n
    dist[src] = 0.0
    relaxed = 0
    for _ in range(n):
        best = -1
        bestd = float("inf")
        for v in range(n):
            if not seen[v] and dist[v] < bestd:
                bestd = dist[v]
                best = v
        if best < 0:
            break
        seen[best] = True
        row = w[best]
        for u in range(n):
            cand = bestd + row[u]
            if row[u] > 0 and cand < dist[u]:
                dist[u] = cand
                relaxed += 1
    return dist, relaxed


def topological_sort(adj, n):
    indeg = [0] * n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    ready = []
    for v in range(n):
        if indeg[v] == 0:
            ready.append(v)
    order = []
    head = 0
    while head < len(ready):
        u = ready[head]
        head += 1
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    cyclic = len(order) != n
    return order, cyclic


def union_find_components(edges, n):
    parent = list(range(n))
    rank = [0] * n
    merges = 0
    for e in edges:
        a = e[0]
        b = e[1]
        ra = a
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = parent[ra]
        rb = b
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = parent[rb]
        if ra == rb:
            continue
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        else:
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1
        merges += 1
    return n - merges, parent


def kmp_search(text, pattern):
    m = len(pattern)
    fail = [0] * m
    k = 0
    for i in range(1, m):
        while k and pattern[k] != pattern[i]:
            k = fail[k - 1]
        if pattern[k] == pattern[i]:
            k += 1
        fail[i] = k
    hits = []
    q = 0
    comparisons = 0
    for i in range(len(text)):
        c = text[i]
        while q and pattern[q] != c:
            q = fail[q - 1]
            comparisons += 1
        if pattern[q] == c:
            q += 1
        if q == m:
            hits.append(i - m + 1)
            q = fail[q - 1]
    return hits, comparisons


def simplex_pivot(tableau, rows, cols, pr, pc):
    piv = tableau[pr][pc]
    scale = 1.0 / piv
    prow = tableau[pr]
    for j in range(cols):
        prow[j] = prow[j] * scale
    updates = 0
    for i in range(rows):
        if i == pr:
            continue
        row = tableau[i]
        factor = row[pc]
        if factor == 0.0:
            continue
        for j in range(cols):
            row[j] = row[j] - factor * prow[j]
        updates += 1
    return tableau, updates


def newton_sqrt(x, iters, tol):
    guess = x / 2.0 if x > 1.0 else 1.0
    delta = 0.0
    used = 0
    for _ in range(iters):
        nxt = 0.5 * (guess + x / guess)
        delta = nxt - guess
        guess = nxt
        used += 1
        if delta < tol and delta > -tol:
            break
    residual = guess * guess - x
    return guess, used, residual


def bisect_root(lo, hi, iters, coef):
    a = lo
    b = hi
    mid = 0.0
    fa = coef[0] + coef[1] * a + coef[2] * a * a
    used = 0
    for _ in range(iters):
        mid = 0.5 * (a + b)
        fm = coef[0] + coef[1] * mid + coef[2] * mid * mid
        if fm == 0.0:
            break
        if (fa < 0) != (fm < 0):
            b = mid
        else:
            a = mid
            fa = fm
        used += 1
    width = b - a
    return mid, used, width


def gauss_elim(A, b, n):
    x = [0.0] * n
    swaps = 0
    for col in range(n):
        piv = col
        best = abs(A[col][col])
        for r in range(col + 1, n):
            v = abs(A[r][col])
            if v > best:
                best = v
                piv = r
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            b[col], b[piv] = b[piv], b[col]
            swaps += 1
        pivot = A[col][col]
        for r in range(col + 1, n):
            f = A[r][col] / pivot
            for c in range(col, n):
                A[r][c] -= f * A[col][c]
            b[r] -= f * b[col]
    for i in range(n - 1, -1, -1):
        acc = b[i]
        for j in range(i + 1, n):
            acc -= A[i][j] * x[j]
        x[i] = acc / A[i][i]
    return x, swaps


def lz77_compress(data, window, lookahead):
    out = []
    pos = 0
    n = len(data)
    matches = 0
    while pos < n:
        start = pos - window if pos > window else 0
        best_len = 0
        best_off = 0
        limit = lookahead if pos + lookahead <= n else n - pos
        for cand in range(start, pos):
            length = 0
            while length < limit and data[cand + length] == data[pos + length]:
                length += 1
            if length > best_len:
                best_len = length
                best_off = pos - cand
        if best_len > 2:
            out.append((best_off, best_len))
            pos += best_len
            matches += 1
        else:
            out.append((0, data[pos]))
            pos += 1
    return out, matches


def huffman_code_lengths(freqs):
    nodes = []
    for i in range(len(freqs)):
        nodes.append((freqs[i], i, -1, -1))
    lengths = [0] * len(freqs)
    active = list(range(len(nodes)))
    merges = 0
    while len(active) > 1:
        first = -1
        second = -1
        for idx in active:
            if first < 0 or nodes[idx][0] < nodes[first][0]:
                second = first
                first = idx
            elif second < 0 or nodes[idx][0] < nodes[second][0]:
                second = idx
        total = nodes[first][0] + nodes[second][0]
        nodes.append((total, -1, first, second))
        active.remove(first)
        active.remove(second)
        active.append(len(nodes) - 1)
        merges += 1
    return lengths, merges


def interval_merge(intervals):
    ordered = sorted(intervals)
    out = []
    cur_lo = 0
    cur_hi = 0
    started = False
    overlaps = 0
    for iv in ordered:
        lo = iv[0]
        hi = iv[1]
        if not started:
            cur_lo = lo
            cur_hi = hi
            started = True
        elif lo <= cur_hi:
            overlaps += 1
            if hi > cur_hi:
                cur_hi = hi
        else:
            out.append((cur_lo, cur_hi))
            cur_lo = lo
            cur_hi = hi
    if started:
        out.append((cur_lo, cur_hi))
    return out, overlaps


def sliding_window_max(xs, k):
    out = []
    deque = []
    head = 0
    n = len(xs)
    evictions = 0
    for i in range(n):
        v = xs[i]
        while len(deque) > head and xs[deque[-1]] <= v:
            deque.pop()
            evictions += 1
        deque.append(i)
        if deque[head] <= i - k:
            head += 1
        if i >= k - 1:
            out.append(xs[deque[head]])
    return out, evictions


def json_escape(s, extra):
    out = ""
    escaped = 0
    for ch in s:
        code = ord(ch)
        if ch == '"' or ch == "\\":
            out += "\\" + ch
            escaped += 1
        elif code < 32:
            hexpart = hex(code)[2:]
            pad = "0" * (4 - len(hexpart))
            out += "\\u" + pad + hexpart
            escaped += 1
        elif ch in extra:
            out += "\\" + extra[ch]
            escaped += 1
        else:
            out += ch
    return out, escaped


def http_parse_request(lines):
    method = ""
    path = ""
    version = ""
    headers = {}
    bad = 0
    first = True
    for raw in lines:
        line = raw.strip()
        if first:
            parts = line.split(" ")
            if len(parts) == 3:
                method = parts[0]
                path = parts[1]
                version = parts[2]
            else:
                bad += 1
            first = False
            continue
        if not line:
            break
        pos = line.find(":")
        if pos < 0:
            bad += 1
            continue
        headers[line[:pos].lower()] = line[pos + 1:].strip()
    return method, path, version, headers, bad


def checksum_ip(header):
    total = 0
    i = 0
    n = len(header)
    carries = 0
    while i + 1 < n:
        word = (header[i] << 8) + header[i + 1]
        total += word
        if total > 0xFFFF:
            total = (total & 0xFFFF) + 1
            carries += 1
        i += 2
    if i < n:
        total += header[i] << 8
    result = (~total) & 0xFFFF
    return result, carries


def page_table_walk(vaddr, tables, levels, bits):
    entry = 0
    table = tables
    faults = 0
    shift = levels * bits
    for lvl in range(levels):
        shift -= bits
        index = (vaddr >> shift) & ((1 << bits) - 1)
        if index >= len(table):
            faults += 1
            break
        entry = table[index]
        if entry == 0:
            faults += 1
            break
        table = entry if isinstance(entry, list) else []
    offset = vaddr & ((1 << bits) - 1)
    frame = entry if faults == 0 else 0
    return frame, offset, faults


def lru_touch(order, cap, key):
    hit = False
    pos = -1
    for i in range(len(order)):
        if order[i] == key:
            pos = i
            hit = True
            break
    evicted = None
    if hit:
        order.pop(pos)
    elif len(order) >= cap:
        evicted = order.pop(0)
    order.append(key)
    size = len(order)
    return order, hit, evicted, size


def ring_buffer_push(buf, head, tail, cap, items):
    dropped = 0
    written = 0
    h = head
    t = tail
    for item in items:
        nxt = (h + 1) % cap
        if nxt == t:
            t = (t + 1) % cap
            dropped += 1
        buf[h] = item
        h = nxt
        written += 1
    used = (h - t) % cap
    return buf, h, t, dropped, written, used


def bitset_popcount_range(words, lo, hi, wordbits):
    first = lo // wordbits
    last = hi // wordbits
    total = 0
    touched = 0
    for wi in range(first, last + 1):
        w = words[wi]
        if wi == first:
            w = w >> (lo % wordbits) << (lo % wordbits)
        if wi == last:
            keep = hi % wordbits
            w = w & ((1 << keep) - 1)
        while w:
            w = w & (w - 1)
            total += 1
        touched += 1
    return total, touched


def poly_eval_horner(coefs, x, modulus):
    acc = 0
    terms = 0
    reductions = 0
    for i in range(len(coefs) - 1, -1, -1):
        acc = acc * x + coefs[i]
        terms += 1
        if acc >= modulus:
            acc = acc % modulus
            reductions += 1
    sign = -1 if acc < 0 else 1
    return acc, terms, reductions, sign


def median_of_medians(arr, group):
    data = list(arr)
    n = len(data)
    medians = []
    i = 0
    while i < n:
        chunk = sorted(data[i:i + group])
        medians.append(chunk[len(chunk) // 2])
        i += group
    medians.sort()
    pivot = medians[len(medians) // 2]
    below = 0
    above = 0
    for v in data:
        if v < pivot:
            below += 1
        elif v > pivot:
            above += 1
    return pivot, below, above


def trapezoid_integrate(coefs, a, b, steps):
    h = (b - a) / steps
    total = 0.0
    prev = 0.0
    for i in range(len(coefs)):
        prev += coefs[i] * a ** i
    evals = 1
    for s in range(1, steps + 1):
        x = a + h * s
        cur = 0.0
        for i in range(len(coefs)):
            cur += coefs[i] * x ** i
        total += 0.5 * h * (prev + cur)
        prev = cur
        evals += 1
    return total, evals, h


def rgb_to_hsv(r, g, b):
    mx = r if r > g else g
    if b > mx:
        mx = b
    mn = r if r < g else g
    if b < mn:
        mn = b
    delta = mx - mn
    v = mx
    s = delta / mx if mx else 0.0
    if delta == 0:
        h = 0.0
    elif mx == r:
        h = 60.0 * (((g - b) / delta) % 6)
    elif mx == g:
        h = 60.0 * ((b - r) / delta + 2)
    else:
        h = 60.0 * ((r - g) / delta + 4)
    return h, s, v


def stable_partition(items, pivot):
    left = []
    right = []
    moved = 0
    kept = 0
    for it in items:
        if it < pivot:
            left.append(it)
            kept += 1
        else:
            right.append(it)
            moved += 1
    out = left
    for it in right:
        out.append(it)
    boundary = len(left)
    return out, boundary, moved, kept


def wavefront_relax(grid, rows, cols, iters):
    changes = 0
    for _ in range(iters):
        touched = 0
        for i in range(1, rows):
            row = grid[i]
            above = grid[i - 1]
            for j in range(1, cols):
                cand = above[j] + row[j - 1]
                if cand < row[j]:
                    row[j] = cand
                    touched += 1
        changes += touched
        if touched == 0:
            break
    corner = grid[rows - 1][cols - 1]
    return grid, changes, corner


CORPUS = [
    bubble_sort, binary_search, gcd_lcm, matrix_multiply, run_length_encode,
    word_frequencies, dot_product_normalized, parse_ini, csv_split, levenshtein,
    quickselect, merge_sorted, histogram_equalize, moving_average, crc32_update,
    base64_encode_chunk, tokenize_expr, eval_rpn, shunting_yard, bfs_shortest,
    dijkstra_dense, topological_sort, union_find_components, kmp_search, simplex_pivot,
    newton_sqrt, bisect_root, gauss_elim, lz77_compress, huffman_code_lengths,
    interval_merge, sliding_window_max, json_escape, http_parse_request, checksum_ip,
    page_table_walk, lru_touch, ring_buffer_push, bitset_popcount_range, poly_eval_horner,
    median_of_medians, trapezoid_integrate, rgb_to_hsv, stable_partition, wavefront_relax,
]


def bytecode_instances(limit: int | None = None) -> list[Instance]:
    """Interference graphs of the corpus, sorted by size (small first)."""
    out = [interference_graph(fn) for fn in CORPUS]
    out.sort(key=lambda inst: (inst.n, inst.name))
    return out if limit is None else out[:limit]


def control_instances(sizes, rng: np.random.Generator, densities=None) -> list[Instance]:
    """Matched controls: one chordal (interval) graph and one G(n, m) per (n, m) pair."""
    out = []
    for n, m in zip(sizes, densities or [None] * len(sizes)):
        iv = interval_graph(n, rng)
        out.append(iv)
        out.append(random_graph(n, iv.graph.number_of_edges() if m is None else m, rng))
    return out
