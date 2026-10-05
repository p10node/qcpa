"""Edge coverage of pure-Python targets via sys.settrace, and an AFL-style havoc mutator that grows a
seed corpus from a target's starting inputs. Coverage unit = (code object, previous line, line) transitions
inside the traced modules' source files (AFL's edge tuples, minus the hash collisions)."""
from __future__ import annotations
import importlib
import re
import sys
import numpy as np
from .targets import Target


class EdgeTracer:
    def __init__(self, target: Target):
        files = set(); self.caches = []
        for m in target.modules:
            try:
                mod = importlib.import_module(m); files.add(mod.__file__)
                for name in dir(mod):
                    obj = getattr(mod, name, None)
                    if callable(getattr(obj, "cache_clear", None)):
                        self.caches.append(obj.cache_clear)      # lru_caches make coverage order-dependent
            except Exception:
                pass
        self.files = files
        self.edges: set[tuple] = set()
        self._prev: dict = {}

    def _local(self, frame, event, arg):
        if event == "line":
            key = id(frame)
            code = frame.f_code
            self.edges.add((code.co_filename, code.co_name, self._prev.get(key, -1), frame.f_lineno))
            self._prev[key] = frame.f_lineno
        elif event == "return":
            self._prev.pop(id(frame), None)
        return self._local

    def _global(self, frame, event, arg):
        if event == "call" and frame.f_code.co_filename in self.files:
            return self._local
        return None

    def run(self, data: bytes) -> frozenset:
        self.edges = set(); self._prev = {}
        for clear in self.caches:
            clear()
        re.purge()                                              # re's compiled-pattern cache is shared by every target
        old = sys.gettrace()
        sys.settrace(self._global)
        try:
            self.target_run(data)
        finally:
            sys.settrace(old)
        return frozenset(self.edges)

    def target_run(self, data):
        raise NotImplementedError


def trace_edges(target: Target, data: bytes, tracer: EdgeTracer | None = None) -> frozenset:
    t = tracer or EdgeTracer(target)
    t.target_run = target.run
    return t.run(data)


# ---------------------------------------------------------------- AFL-style havoc mutations
def havoc(data: bytes, rng: np.random.Generator, tokens: list[bytes], corpus: list[bytes], max_len: int = 4096) -> bytes:
    b = bytearray(data)
    n_ops = int(rng.integers(1, 9))
    for _ in range(n_ops):
        op = int(rng.integers(0, 10))
        if len(b) == 0 and op not in (5, 7, 8):
            op = 5
        if op == 0:      # bit flip
            i = int(rng.integers(len(b))); b[i] ^= 1 << int(rng.integers(8))
        elif op == 1:    # random byte
            i = int(rng.integers(len(b))); b[i] = int(rng.integers(256))
        elif op == 2:    # interesting byte
            i = int(rng.integers(len(b))); b[i] = int(rng.choice([0, 1, 9, 10, 13, 32, 34, 39, 45, 48, 58, 61, 91, 93, 123, 125, 127, 255]))
        elif op == 3:    # delete block
            i = int(rng.integers(len(b))); ln = int(rng.integers(1, min(16, len(b) - i) + 1)); del b[i:i + ln]
        elif op == 4:    # duplicate block
            i = int(rng.integers(len(b))); ln = int(rng.integers(1, min(32, len(b) - i) + 1)); j = int(rng.integers(len(b) + 1)); b[j:j] = b[i:i + ln]
        elif op == 5:    # insert dictionary token
            tok = tokens[int(rng.integers(len(tokens)))] if tokens else b"x"
            j = int(rng.integers(len(b) + 1)); b[j:j] = tok
        elif op == 6:    # overwrite with token
            tok = tokens[int(rng.integers(len(tokens)))] if tokens else b"x"
            j = int(rng.integers(len(b))); b[j:j + len(tok)] = tok
        elif op == 7:    # splice with another corpus entry
            other = corpus[int(rng.integers(len(corpus)))]
            if other:
                k = int(rng.integers(len(other))); j = int(rng.integers(len(b) + 1)); b = b[:j] + bytearray(other[k:]) if rng.random() < 0.5 else bytearray(other[:k]) + b[j:]
        elif op == 8:    # insert random bytes
            j = int(rng.integers(len(b) + 1)); b[j:j] = bytes(rng.integers(0, 256, size=int(rng.integers(1, 8))).astype(np.uint8))
        elif op == 9:    # truncate
            if len(b) > 1:
                b = b[:int(rng.integers(1, len(b)))]
        if len(b) > max_len:
            b = b[:max_len]
    return bytes(b)


def grow_corpus(target: Target, n_seeds: int, rng: np.random.Generator, coverage_guided: bool = True) -> tuple[list[bytes], list[frozenset]]:
    """AFL-like loop: pick a queue entry (favouring recent, coverage-increasing ones when guided), havoc it,
    keep every mutant as a seed (a corpus *before* cmin keeps all inputs a fuzzer saved; we also keep
    non-increasing ones to make the minimisation non-trivial). Returns seeds and their edge sets."""
    tracer = EdgeTracer(target); tracer.target_run = target.run
    seeds, covs = [], []
    seen: set = set()
    queue = []
    for s in target.seeds:
        c = tracer.run(s); seeds.append(s); covs.append(c); seen |= c; queue.append(s)
    while len(seeds) < n_seeds:
        parent = queue[int(rng.integers(len(queue)))] if not coverage_guided or rng.random() < 0.5 else queue[-1 - int(rng.integers(min(len(queue), 8)))]
        child = havoc(parent, rng, target.tokens, seeds)
        c = tracer.run(child)
        seeds.append(child); covs.append(c)
        if coverage_guided and not c <= seen:
            seen |= c; queue.append(child)
        elif rng.random() < 0.05:
            queue.append(child)
    return seeds, covs
